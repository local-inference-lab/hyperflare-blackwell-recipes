# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation-time overlap-vs-serial composition tuning for Nemotron-H blocks."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
import gc
import hashlib
import json

import torch
from b12x.preparation import PreparedCall, get_active_sm_count, is_composite_plan

from hyperflare_recipes.components._cuda_device import cuda_device_context
from hyperflare_recipes.components.pdl_compile import pdl_compile_options
from ignition.preparation.capture import capture_forwards, reset_captured_graphs
from ignition.preparation.composition_tuning import (
    PreparedComposition,
    composition_race_session,
    plan_identity,
    race_compositions,
)
from ignition.preparation.execution import GraphSignature
from hyperflare_recipes.components.weights import transient_storage_context
from ignition.preparation.persistent import active_core_storage
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

OVERLAP_SCHEDULE_SERIAL = "serial"
OVERLAP_SCHEDULE_OVERLAPPED = "overlapped"
OVERLAP_SCHEDULES = (OVERLAP_SCHEDULE_SERIAL, OVERLAP_SCHEDULE_OVERLAPPED)

MAMBA_OVERLAP_RACE_MAX_TOKENS = 64
DRAFT_MLP_OVERLAP_RACE_MAX_TOKENS = 64
DEFAULT_OVERLAP_RTOL = 2e-2
DEFAULT_OVERLAP_ATOL = 2e-2

_OVERLAP_OPERATION = "nemotron_h.projection_overlap"
_OVERLAP_WORKLOAD_VERSION = 1


def session_autotune_enabled(session) -> bool:
    """Return whether ``session`` has preparation-time autotuning enabled."""
    if session is None:
        return False
    effort = getattr(session, "autotune_effort", None)
    if effort is not None:
        return str(effort).lower() != "off" and bool(getattr(session, "autotune", True))
    return bool(getattr(session, "autotune", False))


def is_sm121_device(device) -> bool:
    """Return whether ``device`` is a CUDA SM121 GPU."""
    resolved = torch.device(device)
    return resolved.type == "cuda" and torch.cuda.get_device_capability(resolved) == (
        12,
        1,
    )


def active_sm_count_for_device(device) -> int:
    """Return the active compute SM count for ``device`` (respecting Green Contexts)."""
    if device is None:
        return 1
    resolved = torch.device(device)
    if resolved.type != "cuda":
        return 1
    return max(1, int(get_active_sm_count(resolved)))


def default_mamba_overlap_schedule(tokens: int, device) -> str:
    """Conservative fallback schedule used when autotuning is disabled."""
    max_tokens = 16 if is_sm121_device(device) else MAMBA_OVERLAP_RACE_MAX_TOKENS
    return (
        OVERLAP_SCHEDULE_OVERLAPPED
        if int(tokens) <= max_tokens
        else OVERLAP_SCHEDULE_SERIAL
    )


def default_draft_mlp_overlap_schedule(tokens: int, device) -> str:
    """Conservative fallback schedule used when autotuning is disabled."""
    overlap = int(tokens) <= 16 or not is_sm121_device(device)
    return OVERLAP_SCHEDULE_OVERLAPPED if overlap else OVERLAP_SCHEDULE_SERIAL


def weight_format_signature(weight) -> str:
    """Return a compact, stable descriptor of a linear weight format."""
    if weight is None:
        return "none"
    if isinstance(weight, torch.Tensor):
        return f"tensor:{weight.dtype}:{tuple(weight.shape)}"
    parts = [type(weight).__name__]
    for attr in ("out_features", "in_features", "global_scale_kind", "dtype"):
        value = getattr(weight, attr, None)
        if value is not None:
            parts.append(f"{attr}={value}")
    if getattr(weight, "activation_global_scale", None) is not None:
        parts.append("static_act_scale=1")
    return ":".join(parts)


def _require_positive_int(name: str, value: int) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _normalize_signature(signature: Mapping[str, object] | str) -> str:
    if isinstance(signature, str):
        return signature
    return json.dumps(dict(signature), sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True)
class ProjectionOverlapKey:
    """Catalog-independent geometry key for coalescing overlap-vs-serial races."""

    kind: str
    rows: int
    hidden: int
    active_sms: int
    signature: str

    def to_geometry(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "rows": self.rows,
            "hidden": self.hidden,
            "active_sms": self.active_sms,
            "signature": self.signature,
        }


def make_projection_overlap_key(
    *,
    kind: str,
    rows: int,
    hidden: int,
    signature: Mapping[str, object] | str,
    device=None,
    active_sms: int | None = None,
) -> ProjectionOverlapKey:
    """Build a normalized ``ProjectionOverlapKey`` incorporating active SM count."""
    if not kind:
        raise ValueError("projection overlap key requires a non-empty kind")
    sms = active_sm_count_for_device(device) if active_sms is None else active_sms
    return ProjectionOverlapKey(
        kind=str(kind),
        rows=_require_positive_int("rows", int(rows)),
        hidden=_require_positive_int("hidden", int(hidden)),
        active_sms=_require_positive_int("active_sms", int(sms)),
        signature=_normalize_signature(signature),
    )


@dataclass(frozen=True)
class ProjectionOverlapTrial:
    """Representative trial fixture for racing serial vs overlapped projection schedules."""

    build_candidate_forward: Callable[[str], Callable[[], None]]
    plans: tuple[tuple[str, object], ...]
    output_tensor: torch.Tensor
    produce_inputs: tuple[Callable[[], None], ...]
    holdout_producers: tuple[Callable[[], None], ...] = ()
    reset_output: Callable[[], None] | None = None
    prepare_state: Callable[[], None] | None = None
    cleanup: Callable[[], None] | None = None
    resident_bytes: int = 0
    signature_kind: str = "decode"
    numerics: str = "bf16-projection-overlap-v1"
    workload: Mapping[str, object] | None = None
    benchmark_repetitions: int = 8
    rtol: float = DEFAULT_OVERLAP_RTOL
    atol: float = DEFAULT_OVERLAP_ATOL


class _SingleRankCoordinator:
    """In-process single-rank coordinator for local ``race_compositions`` calls."""

    ranks = (0,)

    @staticmethod
    def barrier(key, ranks) -> None:
        del key, ranks

    @staticmethod
    def same_on_every_rank(value) -> bool:
        del value
        return True

    def __call__(self, progress):
        if progress.ready_collective_tuning is not None:
            return (progress.ready_collective_tuning,)
        if progress.ready_collectives:
            return progress.ready_collectives[0].key
        return None


_SINGLE_RANK_COORDINATOR = _SingleRankCoordinator()


def _identifiable_plans(
    plans: Sequence[tuple[str, object]],
) -> tuple[tuple[str, object], ...]:
    kept = []
    for role, plan in plans:
        if plan is None:
            continue
        if is_composite_plan(plan) or (
            getattr(plan, "selection", None) is not None
            and getattr(plan, "prepared", None) is not None
        ):
            kept.append((str(role), plan))
    return tuple(kept)


def collect_projection_plans(
    *role_and_projections: tuple[str, object],
    extra_plans: Sequence[tuple[str, object]] = (),
) -> tuple[tuple[str, object], ...]:
    """Collect materialized child plans from projections and auxiliary operators."""
    plans: list[tuple[str, object]] = []
    for role, projection in role_and_projections:
        if projection is None:
            continue
        multi = getattr(projection, "plans", None)
        if multi is not None:
            for idx, sub in enumerate(multi):
                if sub is not None:
                    plans.append((f"{role}.{idx}", sub))
        else:
            plan = getattr(projection, "plan", None)
            if plan is not None:
                plans.append((role, plan))
        qplan = getattr(projection, "quantizer_plan", None)
        if qplan is not None:
            plans.append((f"{role}_quantizer", qplan))
    for role, plan in extra_plans:
        if plan is not None:
            plans.append((role, plan))
    return tuple(plans)


def child_plans_digest(plans: Sequence[tuple[str, object]]) -> str:
    """Hash materialized child plan identities so heterogeneous layers never coalesce."""
    identifiable = _identifiable_plans(plans)
    if not identifiable:
        return "none"
    payload = [(role, plan_identity(plan)) for role, plan in identifiable]
    return hashlib.sha256(repr(payload).encode("utf-8")).hexdigest()[:16]


def _validate_candidates(
    default_schedule: str, candidates: Sequence[str] | None = None
) -> tuple[str, ...]:
    chosen = OVERLAP_SCHEDULES if candidates is None else tuple(candidates)
    if not chosen or any(c not in OVERLAP_SCHEDULES for c in chosen):
        raise ValueError(f"unsupported overlap schedule candidates: {chosen!r}")
    if len(set(chosen)) != len(chosen):
        raise ValueError(f"duplicate overlap schedule candidates: {chosen!r}")
    if default_schedule not in chosen:
        raise ValueError(
            f"default overlap schedule {default_schedule!r} not in {chosen!r}"
        )
    return chosen


def _session_overlap_cache(session) -> dict[tuple[object, ...], dict[str, object]]:
    cache = getattr(session, "_nemotron_projection_overlap_cache", None)
    if cache is None:
        cache = {}
        session._nemotron_projection_overlap_cache = cache
    return cache


def _overlap_session_cache_key(
    key: ProjectionOverlapKey,
    candidates: tuple[str, ...],
    *,
    cache_policy: str,
    numerics: str,
    rtol: float,
    atol: float,
    plan_digest: str,
    group_identity: str | None = None,
) -> tuple[object, ...]:
    if group_identity is not None:
        return (
            "distributed",
            str(group_identity),
            candidates,
            str(cache_policy),
            str(numerics),
            float(rtol),
            float(atol),
        )
    return (
        key,
        candidates,
        str(cache_policy),
        str(numerics),
        float(rtol),
        float(atol),
        str(plan_digest),
    )


def _forward_names(
    key: ProjectionOverlapKey,
    candidates: tuple[str, ...],
    *,
    plan_digest: str,
    group_identity: str | None = None,
) -> dict[str, str]:
    payload = (
        group_identity
        if group_identity is not None
        else f"{key.kind}:{key.rows}:{key.hidden}:{key.active_sms}:{key.signature}:{plan_digest}"
    )
    sig_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
    return {
        schedule: f"overlap_{key.kind}_{key.rows}_{sig_hash}_{schedule}"
        for schedule in candidates
    }


def _overlap_signature(
    key: ProjectionOverlapKey, signature_kind: str
) -> GraphSignature:
    if signature_kind == "prefill":
        return GraphSignature("prefill", 1, key.rows, ())
    return GraphSignature("decode", key.rows, 1, ())


def _relative_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float(), b.float()
    return float((af - bf).norm().item() / (bf.norm().item() + 1e-6))


def measure_reference_repeatability(
    samples: Sequence[torch.Tensor],
    *,
    reference_schedule: str,
    rtol: float,
    atol: float,
) -> tuple[torch.Tensor, float, float, float]:
    """Measure reference self-repeatability and enforce hard safety ceilings."""
    ref0 = samples[0]
    if not torch.isfinite(ref0).all():
        raise AssertionError(
            f"reference schedule {reference_schedule!r} produced non-finite output"
        )
    ref_scale = max(1.0, float(ref0.float().abs().max().item()))
    ref_max_jitter = max(
        (
            float((ref0.float() - sample.float()).abs().max().item())
            for sample in samples[1:]
        ),
        default=0.0,
    )
    ref_l2_jitter = max(
        (_relative_l2(ref0, sample) for sample in samples[1:]), default=0.0
    )
    ref_l2_cap = min(float(rtol), 0.02)
    ref_max_cap = max(2.0 * float(atol), float(rtol) * ref_scale)
    if ref_l2_jitter > ref_l2_cap:
        raise AssertionError(
            f"reference schedule {reference_schedule!r} self-repeatability rel_l2="
            f"{ref_l2_jitter:.6f} exceeds hard cap {ref_l2_cap:.6f}"
        )
    if ref_max_jitter > ref_max_cap:
        raise AssertionError(
            f"reference schedule {reference_schedule!r} self-repeatability max_abs="
            f"{ref_max_jitter:.6f} exceeds hard cap {ref_max_cap:.6f}"
        )
    return ref0, ref_max_jitter, ref_l2_jitter, ref_scale


def validate_overlap_output_close(
    output: torch.Tensor,
    reference_stats: tuple[torch.Tensor, float, float, float],
    *,
    rtol: float,
    atol: float,
) -> None:
    """Validate candidate output against reference repeatability with hard upper caps."""
    if not torch.isfinite(output).all():
        raise AssertionError("projection overlap candidate produced non-finite output")
    ref0, ref_max_jitter, ref_l2_jitter, ref_scale = reference_stats
    cand_atol_cap = max(2.0 * float(atol), 2.0 * float(rtol) * ref_scale)
    cand_l2_cap = max(float(rtol), 0.02)
    eff_atol = (
        float(atol)
        if ref_max_jitter == 0.0
        else min(max(float(atol), 2.0 * ref_max_jitter), cand_atol_cap)
    )
    torch.testing.assert_close(output, ref0, rtol=rtol, atol=eff_atol)
    cand_l2 = _relative_l2(output, ref0)
    max_l2 = (
        float(rtol)
        if ref_max_jitter == 0.0
        else min(max(float(rtol), 3.0 * ref_l2_jitter), cand_l2_cap)
    )
    if cand_l2 > max_l2:
        raise AssertionError(
            f"projection overlap candidate rel_l2={cand_l2:.6f} exceeds "
            f"repeatability bound {max_l2:.6f}"
        )


def make_bf16_input_patterns(
    rows: int,
    hidden: int,
    device: torch.device,
    *,
    seeds: tuple[int, ...] = (811, 812, 813),
    holdout_seeds: tuple[int, ...] = (814,),
    scale: float = 0.1,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    """Allocate a BF16 trial input buffer and deterministic CPU-seeded patterns."""
    source_buf = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)

    def _pattern(seed: int) -> torch.Tensor:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        return (
            torch.randn((rows, hidden), generator=gen, dtype=torch.bfloat16) * scale
        ).to(device)

    bench_patterns = tuple(_pattern(seed) for seed in seeds)
    holdout_patterns = tuple(_pattern(seed) for seed in holdout_seeds)
    return source_buf, bench_patterns, holdout_patterns


def select_projection_overlap(
    *,
    key: ProjectionOverlapKey,
    default_schedule: str,
    session,
    trial: ProjectionOverlapTrial | None = None,
    coordinator=None,
    cache_policy: str = "cold",
    cache_root=None,
    race_session=None,
    candidates: Sequence[str] | None = None,
    _precompiled: tuple[dict[str, object], dict[str, object]] | None = None,
    _plan_digest: str | None = None,
    _resident_bytes: int | None = None,
    _forward_names_override: dict[str, str] | None = None,
    _skip_session_cache: bool = False,
    _group_identity: str | None = None,
    _race_geometry: dict[str, object] | None = None,
) -> dict[str, object]:
    """Select ``serial`` vs ``overlapped`` via ``race_compositions`` under cold-L2 timing."""
    schedule_candidates = _validate_candidates(default_schedule, candidates)
    if not session_autotune_enabled(session):
        return {
            "implementation": default_schedule,
            "source": "default",
            "cache_hits": 0,
            "benchmarked_candidates": 0,
            "rejected_candidates": 0,
            "coverage": {},
            "session_cache_hit": False,
        }
    if trial is None:
        raise ValueError(
            "enabled projection overlap selection requires a ProjectionOverlapTrial"
        )

    eff_plan_digest = (
        child_plans_digest(trial.plans) if _plan_digest is None else str(_plan_digest)
    )
    cache_key = _overlap_session_cache_key(
        key,
        schedule_candidates,
        cache_policy=cache_policy,
        numerics=trial.numerics,
        rtol=trial.rtol,
        atol=trial.atol,
        plan_digest=eff_plan_digest,
        group_identity=_group_identity,
    )
    session_cache = _session_overlap_cache(session)
    cached = None if _skip_session_cache else session_cache.get(cache_key)
    if cached is not None:
        assert cached["implementation"] in schedule_candidates, (
            f"cached schedule {cached['implementation']!r} not in {schedule_candidates!r}"
        )
        return {**cached, "session_cache_hit": True}

    producers = tuple(trial.produce_inputs)
    if not producers:
        raise ValueError(
            "projection overlap selection requires at least one input producer"
        )
    holdouts = tuple(trial.holdout_producers)
    device = trial.output_tensor.device
    is_cuda = device.type == "cuda"
    child_plans = _identifiable_plans(trial.plans)
    dist_coordinator = (
        None
        if (coordinator is None or coordinator is _SINGLE_RANK_COORDINATOR)
        else coordinator
    )
    race_coordinator = (
        _SINGLE_RANK_COORDINATOR if dist_coordinator is None else dist_coordinator
    )

    reset_fn = (
        partial(trial.output_tensor.fill_, float("nan"))
        if trial.reset_output is None
        else trial.reset_output
    )
    forward_names = (
        _forward_names(key, schedule_candidates, plan_digest=eff_plan_digest)
        if _forward_names_override is None
        else _forward_names_override
    )
    owns_compiled = _precompiled is None
    graphs: dict[str, object] = {} if owns_compiled else _precompiled[0]
    compiled: dict[str, object] = {} if owns_compiled else _precompiled[1]
    expected_outputs: list[tuple[torch.Tensor, float, float, float]] = []
    active_step = [0]

    def _run_producer(index: int, fn: Callable[[], None]) -> None:
        active_step[0] = index
        fn()

    wrapped_producers = tuple(
        partial(_run_producer, i, fn) for i, fn in enumerate(producers)
    )
    wrapped_holdouts = tuple(
        partial(_run_producer, len(producers) + i, fn) for i, fn in enumerate(holdouts)
    )
    clocks = (
        getattr(session, "_tuning_clocks", nullcontext)
        if race_session is None
        else nullcontext
    )
    scope = (
        composition_race_session(
            session, coordinator=race_coordinator, cache_policy=cache_policy
        )
        if race_session is None
        else nullcontext(race_session)
    )
    state_prepared = False
    try:
        if owns_compiled and trial.prepare_state is not None:
            trial.prepare_state()
            state_prepared = True
        with clocks(), scope as active_race_session:
            if owns_compiled:
                signature = _overlap_signature(key, trial.signature_kind)
                forwards = {
                    forward_names[schedule]: trial.build_candidate_forward(schedule)
                    for schedule in schedule_candidates
                }
                signatures = {name: signature for name in forwards}
                wrapped_producers[0]()
                reset_fn()
                if is_cuda:
                    torch.cuda.synchronize(device)
                trial_stream = torch.cuda.Stream(device=device) if is_cuda else None
                if is_cuda:
                    with cuda_device_context(device):
                        trial_pool = torch.cuda.graph_pool_handle()
                else:
                    trial_pool = None
                graphs, compiled = capture_forwards(
                    forwards,
                    signatures,
                    session=active_race_session,
                    device=device,
                    stream=trial_stream,
                    pool=trial_pool,
                    coordinator=dist_coordinator,
                    report_catalog=False,
                    cache_root=cache_root,
                    retain_forwards=True,
                    compile_options=pdl_compile_options(device) if is_cuda else None,
                )

            ref_schedule = (
                OVERLAP_SCHEDULE_SERIAL
                if OVERLAP_SCHEDULE_SERIAL in schedule_candidates
                else default_schedule
            )
            ref_forward = compiled[forward_names[ref_schedule]]
            all_producers = (*wrapped_producers, *wrapped_holdouts)
            for idx, prod in enumerate(all_producers):
                samples = []
                repeat = 2
                for sample_idx in range(repeat):
                    prod()
                    reset_fn()
                    if is_cuda:
                        torch.cuda.synchronize(device)
                    if dist_coordinator is not None:
                        dist_coordinator.barrier(
                            f"projection overlap reference {key.kind}.{idx}.{sample_idx}",
                            dist_coordinator.ranks,
                        )
                    ref_forward()
                    if is_cuda:
                        torch.cuda.synchronize(device)
                    samples.append(trial.output_tensor.clone())
                expected_outputs.append(
                    measure_reference_repeatability(
                        samples,
                        reference_schedule=ref_schedule,
                        rtol=trial.rtol,
                        atol=trial.atol,
                    )
                )

            def validate_fn() -> None:
                validate_overlap_output_close(
                    trial.output_tensor,
                    expected_outputs[active_step[0]],
                    rtol=trial.rtol,
                    atol=trial.atol,
                )

            # Pass owners=() so the b12x race session never retains trial buffers across races;
            # the trial lifetime spans the full race_compositions call and cleans up below.
            prepared_candidates = {}
            for schedule in schedule_candidates:
                forward = compiled[forward_names[schedule]]
                call = PreparedCall(
                    run=forward,
                    output=trial.output_tensor,
                    produce=wrapped_producers[0],
                    benchmark_producers=wrapped_producers,
                    reset=reset_fn,
                    validate=validate_fn,
                    owners=(),
                    capture_safe=True,
                    benchmark_repetitions=trial.benchmark_repetitions,
                )
                prepared_candidates[schedule] = PreparedComposition(
                    forward, child_plans, call
                )

            race_workload = (
                dict(trial.workload)
                if trial.workload is not None
                else {
                    "version": _OVERLAP_WORKLOAD_VERSION,
                    "rows": key.rows,
                    "patterns": len(producers),
                }
            )
            race_workload.setdefault("candidates", list(schedule_candidates))
            resident = (
                int(trial.resident_bytes)
                if _resident_bytes is None
                else int(_resident_bytes)
            )
            chosen = race_compositions(
                prepared_candidates,
                operation=_OVERLAP_OPERATION,
                geometry=key.to_geometry()
                if _race_geometry is None
                else _race_geometry,
                numerics=trial.numerics,
                workload=race_workload,
                default=default_schedule,
                session=session,
                coordinator=race_coordinator,
                cache_policy=cache_policy,
                resident_bytes=resident,
                race_session=active_race_session,
            )
            if dist_coordinator is not None and hasattr(
                dist_coordinator, "same_on_every_rank"
            ):
                if not dist_coordinator.same_on_every_rank(chosen["implementation"]):
                    raise RuntimeError(
                        "ranks selected different projection overlap schedules"
                    )
            winner_forward = compiled[forward_names[chosen["implementation"]]]
            for idx, holdout_prod in enumerate(wrapped_holdouts):
                holdout_prod()
                reset_fn()
                if is_cuda:
                    torch.cuda.synchronize(device)
                if dist_coordinator is not None:
                    dist_coordinator.barrier(
                        f"projection overlap holdout {key.kind}.{idx}",
                        dist_coordinator.ranks,
                    )
                winner_forward()
                if is_cuda:
                    torch.cuda.synchronize(device)
                validate_fn()
    finally:
        if owns_compiled:
            if graphs:
                reset_captured_graphs(graphs, drain_device=device if is_cuda else None)
            for forward in compiled.values():
                forward.retire_after_capture()
            if state_prepared and trial.cleanup is not None:
                trial.cleanup()
        expected_outputs.clear()

    record = dict(chosen)
    session_cache[cache_key] = record
    return {**record, "session_cache_hit": False}


_OVERLAP_TUNING_BATCH_BYTES = 256 << 20


@dataclass
class _OverlapTargetEntry:
    key: ProjectionOverlapKey
    default_schedule: str
    make_trial: Callable[[], ProjectionOverlapTrial]
    apply_schedule: Callable[[str], None]
    plan_signature: Callable[[], str] | None = None
    numerics: str | None = None
    rtol: float = DEFAULT_OVERLAP_RTOL
    atol: float = DEFAULT_OVERLAP_ATOL
    estimated_trial_bytes: int | None = None


def _estimate_group_trial_bytes(
    key: ProjectionOverlapKey, entry: _OverlapTargetEntry
) -> int:
    if entry.estimated_trial_bytes is not None:
        return max(1, int(entry.estimated_trial_bytes))
    return max(1, int(key.rows) * int(key.hidden) * 12)


@dataclass(frozen=True)
class _OverlapGroup:
    key: ProjectionOverlapKey
    plan_sig: str
    entries: tuple[_OverlapTargetEntry, ...]
    group_identity: str | None
    all_ranks_cached: bool
    estimated_bytes: int
    cross_active_sms: tuple[int, ...] | None = None

    def report_geometry(self) -> dict[str, object]:
        geom = self.key.to_geometry()
        if self.cross_active_sms is not None:
            geom["active_sms"] = list(self.cross_active_sms)
        return geom


def _batch_overlap_groups(
    items: list[tuple[int, _OverlapGroup]],
    *,
    budget_bytes: int = _OVERLAP_TUNING_BATCH_BYTES,
) -> list[list[tuple[int, _OverlapGroup]]]:
    """Partition cache-miss overlap groups into deterministic memory-bounded capture batches."""
    limit = max(1, int(budget_bytes))
    batches: list[list[tuple[int, _OverlapGroup]]] = []
    current: list[tuple[int, _OverlapGroup]] = []
    used = 0
    for item in items:
        _, group = item
        size = max(1, int(group.estimated_bytes))
        if current and used + size > limit:
            batches.append(current)
            current, used = [], 0
        current.append(item)
        used += size
    if current:
        batches.append(current)
    return batches


def _static_session_cache_key(
    key: ProjectionOverlapKey,
    plan_sig: str,
    entry: _OverlapTargetEntry,
    schedule_candidates: tuple[str, ...],
    *,
    cache_policy: str,
    group_identity: str | None = None,
) -> tuple[object, ...] | None:
    if entry.numerics is None or entry.plan_signature is None:
        return None
    return _overlap_session_cache_key(
        key,
        schedule_candidates,
        cache_policy=cache_policy,
        numerics=entry.numerics,
        rtol=entry.rtol,
        atol=entry.atol,
        plan_digest=plan_sig,
        group_identity=group_identity,
    )


class ProjectionOverlapTuning:
    """Coalesce Nemotron-H overlap targets by geometry and child plans, race once, and bind."""

    def __init__(self) -> None:
        self._entries: list[_OverlapTargetEntry] = []
        self._total_callbacks: int = 0
        self._seen_callbacks: int = 0
        self._coordinator = None
        self._report: list[dict[str, object]] = []

    def __bool__(self) -> bool:
        return bool(self._entries)

    @property
    def report(self) -> list[dict[str, object]]:
        return list(self._report)

    def register(
        self,
        *,
        key: ProjectionOverlapKey,
        default_schedule: str,
        make_trial: Callable[[], ProjectionOverlapTrial],
        apply_schedule: Callable[[str], None],
        plan_signature: Callable[[], str] | None = None,
        numerics: str | None = None,
        rtol: float = DEFAULT_OVERLAP_RTOL,
        atol: float = DEFAULT_OVERLAP_ATOL,
        estimated_trial_bytes: int | None = None,
    ) -> _OverlapTargetEntry:
        _validate_candidates(default_schedule, None)
        entry = _OverlapTargetEntry(
            key=key,
            default_schedule=default_schedule,
            make_trial=make_trial,
            apply_schedule=apply_schedule,
            plan_signature=plan_signature,
            numerics=numerics,
            rtol=float(rtol),
            atol=float(atol),
            estimated_trial_bytes=estimated_trial_bytes,
        )
        self._entries.append(entry)
        return entry

    def schedule_callback(self, session, *, workspace=None, coordinator=None) -> None:
        """Schedule a counted finalizer so tuning executes once after every binding finalizes."""
        is_recorded = isinstance(session, RecordedPreparationSession)
        is_arena = not is_recorded and isinstance(workspace, ScratchArena)
        if not is_recorded and not is_arena:
            raise TypeError(
                "projection overlap scheduling requires RecordedPreparationSession or ScratchArena"
            )
        if coordinator is not None:
            if self._coordinator is not None and self._coordinator is not coordinator:
                raise ValueError(
                    "conflicting coordinators registered on projection overlap tuning"
                )
            self._coordinator = coordinator

        def _on_finalized() -> None:
            self._seen_callbacks += 1
            if self._seen_callbacks == self._total_callbacks and self._entries:
                eff_coordinator = (
                    self._coordinator
                    if self._coordinator is not None
                    else getattr(session, "_coordinator", None)
                )
                self.tune(session, coordinator=eff_coordinator)

        self._total_callbacks += 1
        if is_recorded:
            session.register_finalizer(_on_finalized)
        else:
            workspace.register_finalizer(_on_finalized)

    def _grouped_entries(
        self,
        *,
        dist_coordinator=None,
        session_cache: dict[tuple[object, ...], dict[str, object]] | None = None,
        cache_policy: str = "cold",
    ) -> list[_OverlapGroup]:
        entries_list = list(self._entries)
        local_plan_sigs: list[str] = []
        local_cache_hits: list[bool] = []
        local_bytes: list[int] = []
        local_static_geoms: list[tuple[str, int, int, str]] = []
        for entry in entries_list:
            plan_sig = (
                "" if entry.plan_signature is None else str(entry.plan_signature())
            )
            schedule_candidates = _validate_candidates(entry.default_schedule, None)
            pre_key = (
                None
                if session_cache is None
                else _static_session_cache_key(
                    entry.key,
                    plan_sig,
                    entry,
                    schedule_candidates,
                    cache_policy=cache_policy,
                )
            )
            local_plan_sigs.append(plan_sig)
            local_cache_hits.append(
                pre_key is not None
                and session_cache is not None
                and pre_key in session_cache
            )
            local_bytes.append(_estimate_group_trial_bytes(entry.key, entry))
            local_static_geoms.append(
                (entry.key.kind, entry.key.rows, entry.key.hidden, entry.key.signature)
            )

        if dist_coordinator is None:
            groups: dict[tuple[ProjectionOverlapKey, str], list[int]] = {}
            for i, entry in enumerate(entries_list):
                bucket_key = (entry.key, local_plan_sigs[i])
                bucket = groups.get(bucket_key)
                if bucket is None:
                    groups[bucket_key] = [i]
                else:
                    if (
                        entries_list[bucket[0]].default_schedule
                        != entry.default_schedule
                    ):
                        raise ValueError(
                            f"conflicting default overlap schedules for {entry.key}: "
                            f"{entries_list[bucket[0]].default_schedule!r} vs {entry.default_schedule!r}"
                        )
                    bucket.append(i)
            return [
                _OverlapGroup(
                    key=static_key,
                    plan_sig=plan_sig,
                    entries=tuple(entries_list[i] for i in idxs),
                    group_identity=None,
                    all_ranks_cached=all(local_cache_hits[i] for i in idxs),
                    estimated_bytes=max(local_bytes[i] for i in idxs),
                )
                for (static_key, plan_sig), idxs in groups.items()
            ]

        import torch.distributed as dist

        local_meta = [
            (
                local_static_geoms[i],
                entries_list[i].key.active_sms,
                local_plan_sigs[i],
                local_bytes[i],
                entries_list[i].default_schedule,
            )
            for i in range(len(entries_list))
        ]
        ranks = [None] * len(dist_coordinator.ranks)
        dist.all_gather_object(ranks, local_meta, group=dist_coordinator.group)
        expected_order = [(item[0], item[4]) for item in local_meta]
        if any(
            [(item[0], item[4]) for item in rank_meta] != expected_order
            for rank_meta in ranks
        ):
            raise ValueError(
                "ranks declared different projection overlap geometries or default schedules"
            )

        cross_groups: dict[
            tuple[tuple[str, int, int, str], tuple[int, ...], tuple[str, ...]],
            list[int],
        ] = {}
        for i, entry in enumerate(entries_list):
            cross_sms = tuple(int(rank_meta[i][1]) for rank_meta in ranks)
            cross_plans = tuple(str(rank_meta[i][2]) for rank_meta in ranks)
            bucket_key = (local_static_geoms[i], cross_sms, cross_plans)
            bucket = cross_groups.get(bucket_key)
            if bucket is None:
                cross_groups[bucket_key] = [i]
            else:
                if entries_list[bucket[0]].default_schedule != entry.default_schedule:
                    raise ValueError(
                        f"conflicting default overlap schedules for {entry.key}: "
                        f"{entries_list[bucket[0]].default_schedule!r} vs {entry.default_schedule!r}"
                    )
                bucket.append(i)

        group_specs: list[tuple[tuple[int, ...], str, int, list[int]]] = []
        local_group_cache: list[tuple[bool, str | None]] = []
        for (static_geom, cross_sms, cross_plans), idxs in cross_groups.items():
            first = idxs[0]
            rep = entries_list[first]
            group_identity = json.dumps(
                {
                    "geom": list(static_geom),
                    "active_sms": list(cross_sms),
                    "plans": list(cross_plans),
                },
                sort_keys=True,
            )
            max_bytes = max(int(rank_meta[i][3]) for rank_meta in ranks for i in idxs)
            group_specs.append((cross_sms, group_identity, max_bytes, idxs))
            schedule_candidates = _validate_candidates(rep.default_schedule, None)
            pre_key = (
                None
                if session_cache is None
                else _static_session_cache_key(
                    rep.key,
                    local_plan_sigs[first],
                    rep,
                    schedule_candidates,
                    cache_policy=cache_policy,
                    group_identity=group_identity,
                )
            )
            cached = (
                None
                if (session_cache is None or pre_key is None)
                else session_cache.get(pre_key)
            )
            local_group_cache.append(
                (
                    cached is not None,
                    None if cached is None else str(cached["implementation"]),
                )
            )

        cache_ranks = [None] * len(dist_coordinator.ranks)
        dist.all_gather_object(
            cache_ranks, local_group_cache, group=dist_coordinator.group
        )

        result: list[_OverlapGroup] = []
        for g_idx, (cross_sms, group_identity, max_bytes, idxs) in enumerate(
            group_specs
        ):
            first = idxs[0]
            rank_cache_entries = [rank_cache[g_idx] for rank_cache in cache_ranks]
            all_cached = (
                all(hit for hit, _ in rank_cache_entries)
                and len({impl for _, impl in rank_cache_entries}) == 1
            )
            result.append(
                _OverlapGroup(
                    key=entries_list[first].key,
                    plan_sig=local_plan_sigs[first],
                    entries=tuple(entries_list[i] for i in idxs),
                    group_identity=group_identity,
                    all_ranks_cached=all_cached,
                    estimated_bytes=max_bytes,
                    cross_active_sms=cross_sms,
                )
            )
        return result

    def tune(
        self,
        session,
        *,
        coordinator=None,
        cache_policy: str = "cold",
        cache_root=None,
        batch_budget_bytes: int = _OVERLAP_TUNING_BATCH_BYTES,
    ) -> list[dict[str, object]]:
        if not self._entries:
            return []

        replica = getattr(session, "tuning_replica", None)
        skip_replica = replica is not None and getattr(replica, "index", 0) != 0
        if not session_autotune_enabled(session) or skip_replica:
            grouped = self._grouped_entries()
            self._entries.clear()
            report = []
            for group in grouped:
                default_schedule = group.entries[0].default_schedule
                for entry in group.entries:
                    entry.apply_schedule(default_schedule)
                report.append(
                    {
                        "geometry": group.key.to_geometry(),
                        "targets": len(group.entries),
                        "implementation": default_schedule,
                        "source": "default",
                        "cache_hits": 0,
                        "benchmarked_candidates": 0,
                        "rejected_candidates": 0,
                        "coverage": {},
                        "session_cache_hit": False,
                    }
                )
            self._report.extend(report)
            return report

        dist_coordinator = (
            None
            if (coordinator is None or coordinator is _SINGLE_RANK_COORDINATOR)
            else coordinator
        )
        race_coordinator = (
            _SINGLE_RANK_COORDINATOR if dist_coordinator is None else dist_coordinator
        )
        session_cache = _session_overlap_cache(session)
        grouped = self._grouped_entries(
            dist_coordinator=dist_coordinator,
            session_cache=session_cache,
            cache_policy=cache_policy,
        )
        self._entries.clear()

        ordered_report: list[dict[str, object] | None] = [None] * len(grouped)
        miss_items: list[tuple[int, _OverlapGroup]] = []
        for idx, group in enumerate(grouped):
            rep = group.entries[0]
            schedule_candidates = _validate_candidates(rep.default_schedule, None)
            pre_cache_key = _static_session_cache_key(
                group.key,
                group.plan_sig,
                rep,
                schedule_candidates,
                cache_policy=cache_policy,
                group_identity=group.group_identity,
            )
            if (
                group.all_ranks_cached
                and pre_cache_key is not None
                and pre_cache_key in session_cache
            ):
                chosen = {**session_cache[pre_cache_key], "session_cache_hit": True}
                for entry in group.entries:
                    entry.apply_schedule(str(chosen["implementation"]))
                ordered_report[idx] = {
                    "geometry": group.report_geometry(),
                    "targets": len(group.entries),
                    **chosen,
                }
            else:
                miss_items.append((idx, group))

        if miss_items:
            storage = active_core_storage()
            clocks = getattr(session, "_tuning_clocks", nullcontext)
            batches = _batch_overlap_groups(miss_items, budget_bytes=batch_budget_bytes)
            any_cuda = False
            with transient_storage_context(storage):
                try:
                    with (
                        clocks(),
                        composition_race_session(
                            session,
                            coordinator=race_coordinator,
                            cache_policy=cache_policy,
                        ) as race_session,
                    ):
                        for batch in batches:
                            batch_cuda = self._tune_batch(
                                batch,
                                session=session,
                                session_cache=session_cache,
                                ordered_report=ordered_report,
                                coordinator=coordinator,
                                dist_coordinator=dist_coordinator,
                                race_session=race_session,
                                cache_policy=cache_policy,
                                cache_root=cache_root,
                            )
                            any_cuda = any_cuda or batch_cuda
                finally:
                    gc.collect()
                    if any_cuda:
                        torch.cuda.empty_cache()

        report = [item for item in ordered_report if item is not None]
        self._report.extend(report)
        return report

    def _tune_batch(
        self,
        batch: list[tuple[int, _OverlapGroup]],
        *,
        session,
        session_cache: dict[tuple[object, ...], dict[str, object]],
        ordered_report: list[dict[str, object] | None],
        coordinator,
        dist_coordinator,
        race_session,
        cache_policy: str,
        cache_root,
    ) -> bool:
        prepared_groups: list[
            tuple[
                int,
                _OverlapGroup,
                ProjectionOverlapTrial | None,
                dict[str, str],
                str,
                tuple[object, ...],
                tuple[str, ...],
            ]
        ] = []
        by_device_forwards: dict[torch.device, dict[str, Callable[[], None]]] = {}
        by_device_signatures: dict[torch.device, dict[str, GraphSignature]] = {}
        by_device_resident_bytes: dict[torch.device, int] = {}
        captured_by_device: dict[
            torch.device, tuple[dict[str, object], dict[str, object]]
        ] = {}
        prepared_trials: list[ProjectionOverlapTrial] = []
        used_cuda = False
        try:
            for idx, group in batch:
                rep = group.entries[0]
                schedule_candidates = _validate_candidates(rep.default_schedule, None)
                if dist_coordinator is None:
                    pre_cache_key = _static_session_cache_key(
                        group.key,
                        group.plan_sig,
                        rep,
                        schedule_candidates,
                        cache_policy=cache_policy,
                    )
                    if pre_cache_key is not None and pre_cache_key in session_cache:
                        prepared_groups.append(
                            (
                                idx,
                                group,
                                None,
                                {},
                                group.plan_sig,
                                pre_cache_key,
                                schedule_candidates,
                            )
                        )
                        continue
                trial = rep.make_trial()
                eff_plan_digest = (
                    group.plan_sig
                    if group.plan_sig
                    else child_plans_digest(trial.plans)
                )
                cache_key = _overlap_session_cache_key(
                    group.key,
                    schedule_candidates,
                    cache_policy=cache_policy,
                    numerics=trial.numerics,
                    rtol=trial.rtol,
                    atol=trial.atol,
                    plan_digest=eff_plan_digest,
                    group_identity=group.group_identity,
                )
                if dist_coordinator is None and cache_key in session_cache:
                    del trial
                    prepared_groups.append(
                        (
                            idx,
                            group,
                            None,
                            {},
                            eff_plan_digest,
                            cache_key,
                            schedule_candidates,
                        )
                    )
                    continue
                if trial.prepare_state is not None:
                    trial.prepare_state()
                    prepared_trials.append(trial)
                forward_names = _forward_names(
                    group.key,
                    schedule_candidates,
                    plan_digest=eff_plan_digest,
                    group_identity=group.group_identity,
                )
                signature = _overlap_signature(group.key, trial.signature_kind)
                device = trial.output_tensor.device
                is_cuda = device.type == "cuda"
                producers = tuple(trial.produce_inputs)
                if not producers:
                    raise ValueError(
                        "projection overlap selection requires at least one input producer"
                    )
                reset_fn = (
                    partial(trial.output_tensor.fill_, float("nan"))
                    if trial.reset_output is None
                    else trial.reset_output
                )
                producers[0]()
                reset_fn()
                if is_cuda:
                    torch.cuda.synchronize(device)
                dev_forwards = by_device_forwards.setdefault(device, {})
                dev_signatures = by_device_signatures.setdefault(device, {})
                by_device_resident_bytes[device] = by_device_resident_bytes.get(
                    device, 0
                ) + int(trial.resident_bytes)
                for schedule in schedule_candidates:
                    name = forward_names[schedule]
                    dev_forwards[name] = trial.build_candidate_forward(schedule)
                    dev_signatures[name] = signature
                prepared_groups.append(
                    (
                        idx,
                        group,
                        trial,
                        forward_names,
                        eff_plan_digest,
                        cache_key,
                        schedule_candidates,
                    )
                )

            for device, dev_forwards in by_device_forwards.items():
                is_cuda = device.type == "cuda"
                trial_stream = torch.cuda.Stream(device=device) if is_cuda else None
                if is_cuda:
                    with cuda_device_context(device):
                        trial_pool = torch.cuda.graph_pool_handle()
                else:
                    trial_pool = None
                captured_by_device[device] = capture_forwards(
                    dev_forwards,
                    by_device_signatures[device],
                    session=race_session,
                    device=device,
                    stream=trial_stream,
                    pool=trial_pool,
                    coordinator=dist_coordinator,
                    report_catalog=False,
                    cache_root=cache_root,
                    retain_forwards=True,
                    compile_options=pdl_compile_options(device) if is_cuda else None,
                )

            for (
                idx,
                group,
                trial,
                forward_names,
                eff_plan_digest,
                cache_key,
                schedule_candidates,
            ) in prepared_groups:
                rep = group.entries[0]
                if trial is None:
                    cached = session_cache[cache_key]
                    chosen = {**cached, "session_cache_hit": True}
                else:
                    dev_graphs, dev_compiled = captured_by_device[
                        trial.output_tensor.device
                    ]
                    group_graphs = {
                        name: dev_graphs[name]
                        for name in forward_names.values()
                        if name in dev_graphs
                    }
                    group_compiled = {
                        name: dev_compiled[name] for name in forward_names.values()
                    }
                    chosen = select_projection_overlap(
                        key=group.key,
                        default_schedule=rep.default_schedule,
                        session=session,
                        trial=trial,
                        coordinator=coordinator,
                        cache_policy=cache_policy,
                        cache_root=cache_root,
                        race_session=race_session,
                        candidates=schedule_candidates,
                        _precompiled=(group_graphs, group_compiled),
                        _plan_digest=eff_plan_digest,
                        _resident_bytes=by_device_resident_bytes[
                            trial.output_tensor.device
                        ],
                        _forward_names_override=forward_names,
                        _skip_session_cache=(dist_coordinator is not None),
                        _group_identity=group.group_identity,
                        _race_geometry=(
                            group.report_geometry()
                            if group.cross_active_sms is not None
                            else None
                        ),
                    )
                for entry in group.entries:
                    entry.apply_schedule(str(chosen["implementation"]))
                ordered_report[idx] = {
                    "geometry": group.report_geometry(),
                    "targets": len(group.entries),
                    **chosen,
                }
        finally:
            used_cuda = any(
                device.type == "cuda" for device in by_device_forwards
            ) or any(device.type == "cuda" for device in captured_by_device)
            for device, (dev_graphs, dev_compiled) in captured_by_device.items():
                if dev_graphs:
                    reset_captured_graphs(
                        dev_graphs,
                        drain_device=device if device.type == "cuda" else None,
                    )
                for forward in dev_compiled.values():
                    forward.retire_after_capture()
            captured_by_device.clear()
            by_device_forwards.clear()
            by_device_signatures.clear()
            for trial in reversed(prepared_trials):
                if trial.cleanup is not None:
                    trial.cleanup()
            prepared_trials.clear()
            prepared_groups.clear()
            trial = None
            producers = None
            reset_fn = None
            dev_forwards = None
            dev_graphs = None
            dev_compiled = None
            group_graphs = None
            group_compiled = None
            forward = None
            gc.collect()
            if used_cuda:
                torch.cuda.empty_cache()
        return used_cuda


def _session_overlap_registry(
    session, *, create: bool
) -> ProjectionOverlapTuning | None:
    if session is None:
        return None
    registry = getattr(session, "_nemotron_projection_overlap_tuning", None)
    if registry is not None or not create:
        return registry
    registry = ProjectionOverlapTuning()
    session._nemotron_projection_overlap_tuning = registry
    return registry


def register_projection_overlap_target(
    session,
    *,
    key: ProjectionOverlapKey,
    default_schedule: str,
    make_trial: Callable[[], ProjectionOverlapTrial],
    apply_schedule: Callable[[str], None],
    plan_signature: Callable[[], str] | None = None,
    numerics: str | None = None,
    rtol: float = DEFAULT_OVERLAP_RTOL,
    atol: float = DEFAULT_OVERLAP_ATOL,
    estimated_trial_bytes: int | None = None,
    workspace=None,
    coordinator=None,
) -> _OverlapTargetEntry | None:
    """Register a Nemotron-H block for preparation-time overlap racing when autotuning is enabled."""
    _validate_candidates(default_schedule, None)
    if not session_autotune_enabled(session):
        return None
    registry = _session_overlap_registry(session, create=True)
    entry = registry.register(
        key=key,
        default_schedule=default_schedule,
        make_trial=make_trial,
        apply_schedule=apply_schedule,
        plan_signature=plan_signature,
        numerics=numerics,
        rtol=rtol,
        atol=atol,
        estimated_trial_bytes=estimated_trial_bytes,
    )
    registry.schedule_callback(session, workspace=workspace, coordinator=coordinator)
    return entry


def mark_projection_overlap_functional(
    session, handle, *, workspace=None, coordinator=None
) -> None:
    """Schedule a post-functional callback so racing runs after functional finalization."""
    if handle is None or not session_autotune_enabled(session):
        return
    registry = _session_overlap_registry(session, create=False)
    if registry is not None:
        registry.schedule_callback(
            session, workspace=workspace, coordinator=coordinator
        )


def _tune_projection_overlaps(
    session,
    *,
    coordinator=None,
    cache_policy: str = "cold",
    cache_root=None,
) -> list[dict[str, object]]:
    """Explicitly run and bind all queued projection overlap races on ``session``."""
    registry = _session_overlap_registry(session, create=False)
    if registry is None or not registry:
        return []
    return registry.tune(
        session,
        coordinator=coordinator,
        cache_policy=cache_policy,
        cache_root=cache_root,
    )


def _projection_overlap_report(session) -> list[dict[str, object]]:
    """Return the recorded overlap-tuning selections for ``session``."""
    registry = _session_overlap_registry(session, create=False)
    return [] if registry is None else registry.report
