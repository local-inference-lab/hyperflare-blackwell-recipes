# SPDX-License-Identifier: Apache-2.0
"""Compare complete sparse record selection after the model has chosen its global-ID merge."""

from dataclasses import asdict
from functools import partial
from hashlib import sha256
import gc
import json

import torch
from b12x.preparation import PreparedCall

from hyperflare_recipes.components._cuda_device import cuda_device_context
from hyperflare_recipes.components.candidate_selection import PreparedCandidateSelection
from hyperflare_recipes.components.pdl_compile import pdl_compile_options
from ignition.preparation.capture import capture_forwards, reset_captured_graphs
from ignition.preparation.composition_tuning import (
    PreparedComposition,
    composition_race_session,
    plan_identity,
    race_compositions,
    trial_session,
)
from ignition.preparation.execution import GraphSignature

from .dcp import TOPK, selection_slots
from .indexer import SharedBuffers
from .local_slots import PreparedLocalSlots


_WORKLOAD = ((521, 512), (331, 8192), (709, 65536), (811, 2048))


def slot_inputs(rank, seed, length, rows=4, world=16):
    """Generate legal rank-local indexer output, including reordered winners and inactive rows."""
    pos_list = [length - 2 + r if r < rows - 1 else (-1 if length != 512 and rows > 1 else length - 2 + r)
                for r in range(rows)]
    if rows >= 4 and length >= 8192:
        # Exercise mixed short (< 2048) and long (>= 2048) rows in C4 multi-request graphs.
        pos_list[rows // 2] = 512
    positions = torch.tensor(pos_list, dtype=torch.int64)
    generator = torch.Generator().manual_seed(seed + rank)
    indices = torch.full((rows, TOPK), -1, dtype=torch.int32)
    scores = torch.full((rows, TOPK), -torch.inf, dtype=torch.float32)
    for row, position in enumerate(positions.tolist()):
        local = max(0, (position + world - rank) // world)
        count = min(local, TOPK)
        indices[row, :count] = torch.randperm(local, generator=generator, dtype=torch.int32)[:count]
        scores[row, :count] = torch.randint(-32, 33, (count,), generator=generator).float()
        if count:
            indices[row, 5:count:83] = -1
            scores[row, 5:count:83] = -torch.inf
            scores[row, 2:count:97] = -torch.inf
            scores[row, 3:count:101] = torch.inf
            scores[row, 7:count:211] = torch.nan
    return indices, scores, positions


class SlotForward:
    """Compare both routes at the same physical-slot output boundary."""

    def __init__(self, trial, direct):
        self.indices, self.scores, self.positions, self.tables = trial.inputs
        self.output = trial.output
        self.merge = trial.merge
        self.direct = trial.local if direct else None
        self.shards = trial.context.shards
        self.cache_pages = trial.geometry.cache_pages

    def __call__(self):
        if self.direct is None:
            packed = self.merge.pack(indices=self.indices, scores=self.scores)
            selected = self.merge.exchange(packed=packed, positions=self.positions)
            selection_slots(selected, self.positions, self.tables, *self.output, self.shards,
                            self.cache_pages, local=True)
        else:
            owners, slots, counts = self.output
            from .local_slots import _select

            _select(self.indices, self.scores, self.positions, self.tables, owners, slots,
                    counts, [], self.direct.handle)
        return self.output


class SlotTrial:
    def __init__(self, context, reduction, geometry, control, session, name, *, defer_patterns=False):
        self.context, self.geometry, self.control = context, geometry, control
        device = context.shards.index.device
        self._device = device
        rows, world = geometry.rows, context.shards.world
        indices = torch.full((rows, TOPK), -1, dtype=torch.int32, device=device)
        scores = torch.full_like(indices, -torch.inf, dtype=torch.float32)
        positions = torch.full((rows,), -1, dtype=torch.int64, device=device)
        tables = torch.empty_strided((rows, geometry.table_columns), (geometry.table_stride, 1),
                                     device=device, dtype=torch.int32)
        columns = torch.arange(geometry.table_columns, device=device, dtype=torch.int32)
        pages = (columns * 7 + 3) % geometry.cache_pages
        pages[3::11] = -1
        pages[8::13] = geometry.cache_pages
        if geometry.table_stride == 0:
            tables[0].copy_(pages)
        else:
            for r in range(rows):
                tables[r].copy_(torch.roll(pages, shifts=r))
        self.inputs = indices, scores, positions, tables
        self.output = torch.empty_like(indices), torch.empty_like(indices), torch.empty_like(positions, dtype=torch.int32)
        self.values = {}
        self.merge = PreparedCandidateSelection(indices, scores, positions, context.shards.index,
            torch.empty_like(indices), world=world, gather_runtime=context.candidates,
            owner_runtime=context.candidate_owners if control == "owner" else None,
            reduction_runtime=reduction if control == "owner" else None, session=session,
            coordinator=context.coordinator, name=name + ".global", buffers=SharedBuffers(self.values, device),
            local_counts=torch.zeros_like(positions, dtype=torch.int32) if control == "owner" else None,
            alternatives=(control,))
        self.merge.bind(control)
        self.merge.functional(session=session)
        self.local = PreparedLocalSlots(*self.inputs, *self.output, cache_pages=geometry.cache_pages,
                                        context=context, session=session, name=name + ".local")
        self.patterns = []
        self.expected = []
        self.index = 0
        if defer_patterns:
            for dest, src in zip(self.inputs[:3], self._build_pattern(0), strict=True):
                dest.copy_(src)
        else:
            self.prepare_patterns()

    def _build_pattern(self, index):
        seed, length = _WORKLOAD[index]
        rows, world = self.geometry.rows, self.context.shards.world
        return tuple(
            t.to(self._device)
            for t in slot_inputs(self.context.shards.rank, seed, length, rows=rows, world=world)
        )

    def prepare_patterns(self):
        if not self.patterns:
            self.patterns = [self._build_pattern(index) for index in range(len(_WORKLOAD))]

    def release_patterns(self):
        self.patterns.clear()
        self.expected.clear()

    def produce(self, index):
        self.index = index
        for dest, src in zip(self.inputs[:3], self.patterns[index], strict=True):
            dest.copy_(src)

    def reset(self):
        for tensor in self.output:
            tensor.fill_(-131)

    def validate(self):
        for observed, expected in zip(self.output, self.expected[self.index], strict=True):
            if not torch.equal(observed, expected):
                raise AssertionError("direct sparse selection changed ordered owners, physical slots or live counts")

    def plans(self, kind):
        return self.merge.plans(self.control) if kind == "global" else (("local-slots", self.local.plan),)

    def resident_bytes(self):
        tensors = [*self.inputs, *self.output, *self.values.values()]
        tensors.extend(tensor for group in (*self.patterns, *self.expected) for tensor in group)
        return sum({tensor.untyped_storage()._cdata: tensor.untyped_storage().nbytes()
                    for tensor in tensors if isinstance(tensor, torch.Tensor)}.values())


def _slot_forward_names(geometry, control):
    identity = sha256(json.dumps((asdict(geometry), control), sort_keys=True).encode()).hexdigest()
    return {kind: f"kimi31-slot-{geometry.rows}-{kind}-{identity}" for kind in ("global", "local")}


def _measure_batch(fixtures, session, namespace):
    if not fixtures:
        return []
    coordinator = fixtures[0][0].context.coordinator
    device = fixtures[0][0].inputs[0].device
    prepared = []
    forwards, signatures = {}, {}
    for trial, bindings in fixtures:
        for local, merge in bindings:
            if (plan_identity(local.plan) != plan_identity(trial.local.plan)
                    or [(role, plan_identity(plan)) for role, plan in merge.plans(merge.implementation)]
                    != [(role, plan_identity(plan)) for role, plan in trial.plans("global")]):
                raise ValueError("slot trial plans differ from the model's sparse selection")
        names = _slot_forward_names(trial.geometry, trial.control)
        for kind, name in names.items():
            forwards[name] = SlotForward(trial, kind == "local")
            signatures[name] = GraphSignature("decode", 1, trial.geometry.rows)
        prepared.append((trial, bindings, names))
    graphs, compiled = {}, {}
    results = []
    try:
        with cuda_device_context(device):
            pool = torch.cuda.graph_pool_handle()
        graphs, compiled = capture_forwards(forwards, signatures, session=session, device=device,
            stream=torch.cuda.Stream(device=device), pool=pool, coordinator=coordinator,
            report_catalog=False, cache_root=namespace, retain_forwards=True,
            compile_options=pdl_compile_options(device))
        with (
            session._tuning_clocks(),
            composition_race_session(session, coordinator=coordinator, cache_policy="warm") as race_session,
        ):
            for trial, bindings, names in prepared:
                trial.prepare_patterns()
                try:
                    for index in range(len(trial.patterns)):
                        trial.produce(index)
                        torch.cuda.synchronize(device)
                        coordinator.barrier(f"slot reference {index}", coordinator.ranks)
                        compiled[names["global"]]()
                        torch.cuda.synchronize(device)
                        trial.expected.append(tuple(t.clone() for t in trial.output))
                    producers = tuple(partial(trial.produce, index) for index in range(len(_WORKLOAD) - 1))
                    candidates = {}
                    for kind, name in names.items():
                        forward = compiled[name]
                        call = PreparedCall(run=forward, output=trial.output[1], produce=producers[0],
                            benchmark_producers=producers, reset=trial.reset, validate=trial.validate, owners=(trial,),
                            capture_safe=True, benchmark_repetitions=8)
                        candidates[kind] = PreparedComposition(forward, trial.plans(kind), call)
                    resident_bytes = sum(t.resident_bytes() for t, _, _ in prepared)
                    result = race_compositions(candidates, operation="interleaved-sparse-selection-slots",
                        geometry=dict(**asdict(trial.geometry), world_size=trial.context.shards.world, topk=TOPK),
                        numerics="ordered-fp32-keys-rank-major-ties-physical-slots", workload=dict(version=2,
                            patterns=_WORKLOAD[:-1]), default="global", session=session, coordinator=coordinator,
                        cache_policy="warm", resident_bytes=resident_bytes, race_session=race_session)
                    trial.produce(len(_WORKLOAD) - 1)
                    trial.reset()
                    torch.cuda.synchronize(device)
                    coordinator.barrier("slot selection holdout", coordinator.ranks)
                    compiled[names[result["implementation"]]]()
                    torch.cuda.synchronize(device)
                    trial.validate()
                    for local, _ in bindings:
                        local.enabled = result["implementation"] == "local"
                    results.append(dict(operation="interleaved-sparse-selection-slots", geometry=asdict(trial.geometry),
                                        global_merge=trial.control, **result))
                finally:
                    trial.release_patterns()
        return results
    finally:
        if graphs:
            reset_captured_graphs(graphs, drain_device=device)
        for forward in compiled.values():
            forward.retire_after_capture()
        graphs.clear()
        compiled.clear()
        forwards.clear()
        for trial, _, _ in prepared:
            trial.values.clear()
        prepared.clear()
        gc.collect()
        with cuda_device_context(device):
            torch.cuda.empty_cache()


def _run_local_slots(registry, session, device, coordinator):
    with trial_session(session, device=device, coordinator=coordinator) as trials:
        grouped = {}
        for geometry, bindings in registry.slot_groups.items():
            for local, merge in bindings:
                grouped.setdefault((geometry, merge.implementation), []).append((local, merge))
        fixtures = [
            (SlotTrial(registry.context, registry.reduction, geometry, control, trials, f"slot_trial.{index}",
                       defer_patterns=True),
             bindings)
            for index, ((geometry, control), bindings) in enumerate(grouped.items())
        ]
        trials.tune(show_progress=False)
        return _measure_batch(fixtures, trials, registry.cache_root)


def tune_local_slots(registry, session, *, transient=None):
    if not registry.slot_groups:
        return []
    from contextlib import nullcontext

    scope = nullcontext if transient is None else transient
    device = registry.context.shards.index.device
    coordinator = registry.context.coordinator
    with scope():
        results = _run_local_slots(registry, session, device, coordinator)
        gc.collect()
        with cuda_device_context(device):
            torch.cuda.empty_cache()
    return results
