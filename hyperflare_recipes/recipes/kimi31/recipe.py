# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Kimi K3.1 Pro MXFP4 preparation parameters and serving defaults."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, Recipe, SamplingDefaults, SpeculativeMethod
from ignition.errors import UsageError
from ignition.parameters import (
    ParameterContext,
    ParameterScope,
    PromptLogprobsParameters,
    SpeculationParameters,
    VisionParameters,
    param,
)

from hyperflare_recipes.parameters import (
    DraftQuantizationParameters,
    HybridContextParallelParameters,
    OnlineMXFP8Parameters,
)
from hyperflare_recipes.recipes.kimi3.recipe import (
    Kimi3Parameters,
    RECIPE as KIMI3,
    _inspect_replacement,
    prepare as prepare_kimi,
    usage,
)
from .dspark_config import DSPARK_REPOSITORY, DSPARK_REVISION, WINDOW_REPOSITORY, WINDOW_REVISION
from .steering import (
    KIMI31_DEFAULT_HIDDEN_SIZE,
    KIMI31_DEFAULT_LAYERS,
    inspect_kimi31_sidecar_path,
)

# Three replicated BF16 projection matrices and two LayerNorm vectors per DSA layer.
_REPLICATED_INDEXER_BYTES = 24 * 2 * (4096 * 1536 + 128 * 7168 + 32 * 7168 + 2 * 128)
# Each full-context draft page has five layers of 128 unit-scale E4M3 latent records.
_DRAFT_PAGE_BYTES = 5 * 128 * 576


@dataclass(frozen=True)
class _SteeringPlan:
    path: str
    sha256: str
    weight_bytes: int


@dataclass(frozen=True)
class Kimi31Parameters(Kimi3Parameters):
    """Preparation parameters for Kimi K3.1 Pro."""

    context_parallel: HybridContextParallelParameters = HybridContextParallelParameters(
        supported_sizes=(4, 8, 16),
        hybrid_topologies=((16, 4), (16, 8)),
        # The DCP-only reduction shrinks from 14 MiB to 512 KiB at C4/W8. Two staging slots with
        # 30 shards release 849,346,560 bytes; let the planner consume at most 64 pages and retain the rest.
        graph_credits=(((16, 8), (849_346_560, 64)),),
    )
    online_mxfp8: OnlineMXFP8Parameters = OnlineMXFP8Parameters(
        default_scope="kda-input",
        supported_scopes=("all", "kda-input", "kda-all"),
    )
    draft_quantization: DraftQuantizationParameters = DraftQuantizationParameters(
        draft_head_choices=("mxfp8", "nvfp4"),
        draft_body_choices=("mxfp8",),
        draft_body_methods=("dflash2", "dspark"),
        markov_head_choices=("fp8",),
    )

    draft_kv_dtype: str | None = param(
        None, flag="--draft-kv-dtype", choices=("fp8", "bf16"), default_label="bf16",
        group="advanced options", scope=ParameterScope.DEPLOYMENT, requires_speculation=True,
        help="store accepted full-context MLA draft records in unit-scale E4M3 or BF16",
    )

    steering_sidecar: str | None = param(
        None, flag="--steering-sidecar", metavar="PATH", value_type=str,
        group="advanced options", scope=ParameterScope.TARGET_WEIGHT, in_dict=False,
        help="safetensors directions for the post-MLP AttnRes mixture or running block sum; "
             "set core_parameters.calibration_scale per request in [0, 2.5] (default 0)",
        status_label=lambda path: f"steering sidecar ({Path(path).name})" if path else None,
    )

    # Parameter copies for TP sizing, compilation and manifest serialization share one file identity.
    _steering_plan: _SteeringPlan | None = field(default=None, kw_only=True, repr=False)

    def __post_init__(self):
        super().__post_init__()
        path = self.steering_sidecar
        if path is None:
            object.__setattr__(self, "_steering_plan", None)
        elif self._steering_plan is None or self._steering_plan.path != path:
            if not isinstance(path, str) or not path.strip():
                raise UsageError("--steering-sidecar requires a non-empty path string")
            try:
                digest, weight_bytes = inspect_kimi31_sidecar_path(
                    path, layer_count=KIMI31_DEFAULT_LAYERS, hidden_size=KIMI31_DEFAULT_HIDDEN_SIZE)
            except (OSError, ValueError) as exc:
                raise UsageError(f"--steering-sidecar: {exc}") from exc
            object.__setattr__(self, "_steering_plan", _SteeringPlan(path, digest, weight_bytes))

    @property
    def expected_steering_sha256(self) -> str | None:
        return None if self._steering_plan is None else self._steering_plan.sha256

    def manifest_parameters(self, context: ParameterContext):
        entries = super().manifest_parameters(context)
        if self._steering_plan is not None:
            entries.append(("kimi31.steering_sidecar_sha256", ParameterScope.TARGET_WEIGHT, self.expected_steering_sha256))
        return entries

    def to_dict(self, context: ParameterContext | None = None) -> dict:
        result = super().to_dict(context)
        if self.steering_sidecar is not None:
            result["steering_sidecar"] = self.steering_sidecar
        return result

    def adjust_rank_costs(self, costs: RankCosts, context: ParameterContext) -> RankCosts:
        if self.speculation is not None and self.speculation.method is None and self.draft_kv_dtype == "fp8":
            # Unit-scale E4M3 halves each full-context draft page and its continuation partial-page copy.
            costs = replace(costs, page_bytes=costs.page_bytes - _DRAFT_PAGE_BYTES,
                            state_row_bytes=costs.state_row_bytes - _DRAFT_PAGE_BYTES)
        return super().adjust_rank_costs(costs, context)

    def adjust_weights_bytes(self, weights_bytes: int, context: ParameterContext) -> int:
        weights_bytes = super().adjust_weights_bytes(weights_bytes, context)
        if self._steering_plan is not None:
            weights_bytes += self._steering_plan.weight_bytes
        if context.world_size is not None and context.world_size > 1:
            # Every K3.1 checkpoint stores one BF16 indexer, but each rank loads a full copy.
            weights_bytes += ((context.world_size - 1) * _REPLICATED_INDEXER_BYTES) // context.world_size
        return weights_bytes

    def validate(self, context: ParameterContext) -> None:
        super().validate(context)
        if self.steering_sidecar is not None and not Path(self.steering_sidecar).expanduser().is_file():
            raise UsageError(f"--steering-sidecar is not a file: {self.steering_sidecar}")
        if self.draft_kv_dtype is not None and (self.speculation is None or self.speculation.method is not None):
            raise UsageError("--draft-kv-dtype requires the full-context MLA draft")
        if self.speculation is not None:
            method = self.speculation.method
            dq = self.draft_quantization
            if method == "dflash2":
                if dq.markov_head_quantization is not None:
                    raise UsageError("DFlash2 has no Markov transition head")
            elif method != "dspark":
                if dq.markov_head_quantization is not None:
                    raise UsageError("Kimi Markov head conversion requires --speculative-method dspark")
                if dq.draft_head_quantization is not None or dq.draft_body_quantization is not None:
                    raise UsageError("Kimi draft conversion requires --speculative-method dspark or dflash2")


def prepare(snapshot, plan, *, compile_forwards, kernel_cache, progress, retain_graphs=False,
            core_storage=None, ranks=None):
    params = plan.parameters
    if not params.context_parallel.enabled:
        raise ValueError("Kimi K3.1 preparation requires context parallelism")
    eff_cp = params.context_parallel.effective_size(plan.world_size)
    if eff_cp not in (4, 8, 16) or eff_cp > plan.world_size:
        raise ValueError("Kimi K3.1 supports DCP4, DCP8 or DCP16 within its tensor-parallel size")
    if plan.speculation is not None and plan.speculation.method == "dflash2":
        from .dflash_config import DRAFT_DIRECTORY as DFLASH_DRAFT_DIRECTORY, REPOSITORY, REVISION

        return prepare_kimi(
            snapshot, plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache,
            progress=progress, retain_graphs=retain_graphs, core_storage=core_storage, ranks=ranks,
            recipe=RECIPE, draft_source=(REPOSITORY, REVISION), draft_directory=DFLASH_DRAFT_DIRECTORY,
        )
    if plan.speculation is not None and plan.speculation.method == "dspark":
        return prepare_kimi(
            snapshot, plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache,
            progress=progress, retain_graphs=retain_graphs, core_storage=core_storage, ranks=ranks,
            recipe=RECIPE, draft_source=(WINDOW_REPOSITORY, WINDOW_REVISION),
        )
    return prepare_kimi(
        snapshot, plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache,
        progress=progress, retain_graphs=retain_graphs, core_storage=core_storage, ranks=ranks,
        recipe=RECIPE, draft_source=(DSPARK_REPOSITORY, DSPARK_REVISION),
    )


_NATIVE_CHECKPOINT = Checkpoint(
    alias="kimi-k3.1-pro", repository="moonshotai/Kimi-K3.1-Pro",
    revision="d9e99b0792a5e93b78ea9bea62a68167e36ddd9e", architecture="KimiK31ForConditionalGeneration",
    stored_bytes=1_561_217_377_280, device_bytes=1_561_217_377_280 + 8_558_149_632,
    draft_bytes=8_558_149_632,
    scale_compressed_device_bytes={"csf": 1_491_026_420_236 + _REPLICATED_INDEXER_BYTES + 8_558_149_632},
)


RECIPE = Recipe(
    name="kimi31",
    served_model_name="Kimi-K3.1-Pro",
    prepare=prepare,
    usage=usage,
    # https://huggingface.co/moonshotai/Kimi-K3.1-Pro#3-evaluation-results
    sampling_defaults=SamplingDefaults(temperature=1., top_p=.95, top_k=-1),
    checkpoints=(_NATIVE_CHECKPOINT,),
    context=1048576,
    page_tokens=128,
    parameters=Kimi31Parameters(
        max_concurrency=32,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        speculation=SpeculationParameters(
            draft_tokens=7,
            max_draft_tokens=7,
            token_capacity=128,
            packed_verification=True,
            graph_budget=64,
            supported_methods=("dspark", "dflash2"),
        ),
        vision=VisionParameters(separable_encoder=True),
        prompt_logprobs=PromptLogprobsParameters(),
    ),
    verification_rows=0,
    max_images=4,
    image_bytes=32 << 20,
    inspect_replacement=partial(_inspect_replacement, native=_NATIVE_CHECKPOINT),
    speculative_methods=MappingProxyType({
        "dflash2": SpeculativeMethod(MappingProxyType({
            8: RankCosts(state_row_bytes=68_710_400, page_bytes=2_174_976, graph_bytes=3 << 29, page_tokens=128 * 8),
            16: RankCosts(state_row_bytes=35_450_112, page_bytes=2_174_976, graph_bytes=9 << 29, page_tokens=128 * 16),
        }), draft_bytes=5_569_622_016, label="DFlash2", mixed_prefill=False),
        "dspark": SpeculativeMethod(MappingProxyType({
            8: RankCosts(state_row_bytes=68_055_296, page_bytes=2_174_976, graph_bytes=3 << 29, page_tokens=128 * 8),
            16: RankCosts(state_row_bytes=35_122_432, page_bytes=2_174_976, graph_bytes=9 << 29, page_tokens=128 * 16),
        }), draft_bytes=7_625_920_512),
    }),
    benchmark_world_sizes=(8, 16),
    b12x_environment=KIMI3.b12x_environment,
    # Graph storage is a planning allowance; actual graph memory is reported after preparation.
    ranks=MappingProxyType({
        8: RankCosts(state_row_bytes=63_549_696, page_bytes=2_174_976 + 2 * _DRAFT_PAGE_BYTES, graph_bytes=3 << 29, page_tokens=128 * 8),
        16: RankCosts(state_row_bytes=33_238_272, page_bytes=2_174_976 + 2 * _DRAFT_PAGE_BYTES, graph_bytes=9 << 29, page_tokens=128 * 16),
    }),
    plain_ranks=MappingProxyType({
        8: RankCosts(state_row_bytes=58_361_088, page_bytes=2_174_976, graph_bytes=3 << 29, page_tokens=128 * 8),
        16: RankCosts(state_row_bytes=30_275_328, page_bytes=2_174_976, graph_bytes=9 << 29, page_tokens=128 * 16),
    }),
)
