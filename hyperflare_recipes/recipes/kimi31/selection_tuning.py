# SPDX-License-Identifier: Apache-2.0

"""Choose complete sparse-candidate compositions during model preparation."""

from functools import cached_property, partial

import torch
from b12x.preparation import PreparedCall

from hyperflare_recipes.components._cuda_device import cuda_device_context
from hyperflare_recipes.components.candidate_selection import PreparedCandidateSelection, CandidateSelectionForward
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

from .indexer import SharedBuffers


def _candidate_pattern(rows, world, topk, rank, seed, count, *, partial_rows=False):
    """Independent finite scores and interleaved IDs with ordinary invalid padding."""
    generator = torch.Generator().manual_seed(seed)
    width = world * topk
    scores = torch.stack([torch.randperm(width, generator=generator) for _ in range(rows)]).float() / width
    local = torch.arange(topk, dtype=torch.int32)[None].expand(rows, -1).clone()
    local[:, torch.arange(topk)*world+rank >= count] = -1
    scores = scores[:, rank*topk:(rank+1)*topk].contiguous()
    scores[local < 0] = -torch.inf
    positions = torch.arange(rows, dtype=torch.int64) + count
    counts = ((torch.arange(topk) * world + rank < count).sum().clamp(max=topk)
              .to(torch.int32).repeat(rows))
    if partial_rows and rows > 1:
        positions[-1] = -1
        local[-1].fill_(-1)
        scores[-1].fill_(-torch.inf)
        counts[-1] = 0
    return local, scores, positions, counts


class _Fixture:
    def __init__(self, rows, context, reduction, session, alternatives=("replicated", "owner")):
        self.rows, self.context, self.step = rows, context, 0
        device, world = context.shards.index.device, context.shards.world
        self.values = {}
        buffers = SharedBuffers(self.values, device)
        self.indices = buffers.buffer("input_ids", (rows, 2048), torch.int32)
        self.scores = buffers.buffer("input_scores", (rows, 2048), torch.float32)
        self.positions = buffers.buffer("positions", (rows,), torch.int64)
        self.counts = buffers.buffer("candidate_counts", (rows,), torch.int32)
        self.output = buffers.buffer("output", (rows, 2048), torch.int32)
        self.selection = PreparedCandidateSelection(self.indices, self.scores, self.positions,
            context.shards.index, self.output, world=world, gather_runtime=context.candidates,
            owner_runtime=context.candidate_owners, reduction_runtime=reduction,
            session=session, coordinator=context.coordinator, name=f"selection_trial.rows{rows}",
            buffers=SharedBuffers(self.values, device, prefix="merge."), local_counts=self.counts, alternatives=alternatives,
            published=getattr(context, "published_candidates", None),
            published_buffers=SharedBuffers(self.values, device, prefix="published."))
        self.forwards = {kind: CandidateSelectionForward(self.selection, kind)
                         for kind in self.selection.alternatives}
        self.patterns = tuple(tuple(value.to(device) for value in _candidate_pattern(
            rows, world, 2048, context.shards.rank, seed, count, partial_rows=partial))
            for seed, count, partial in ((101,256,False), (102,8192,False),
                                         (103,32768,True), (207,4096,True)))
        # A valid ID with nonfinite score in the final slot requires the full-width
        # exceptional path; the counted transport must not hide it as a short tail.
        holdout_ids, holdout_scores, _, _ = self.patterns[-1]
        holdout_ids[:, -1] = 2047
        holdout_scores[:, -1] = float("nan")
        self.expected = []

    def produce(self, index):
        self.step = index
        for target, source in zip((self.indices, self.scores, self.positions, self.counts),
                                  self.patterns[index], strict=True):
            target.copy_(source)

    def validate(self):
        if not torch.equal(self.output, self.expected[self.step]):
            raise AssertionError("candidate composition changed the ordered selected IDs")

    @property
    def nbytes(self):
        tensors = [value for value in self.values.values() if isinstance(value, torch.Tensor)]
        tensors.extend(value for pattern in self.patterns for value in pattern)
        tensors.extend(self.expected)
        return sum({value.untyped_storage()._cdata: value.untyped_storage().nbytes()
                    for value in tensors}.values())


class CandidateSelectionTuning:
    """Bind measured compositions for sparse prefill, decode and verification rows.

    Child plans prepare with the model. Private trials use separate plans and
    tensors, then compare those selected plans with each model binding. Trial
    storage and compiled owners are released before complete-model capture.
    """

    def __init__(self, context, reduction, *, cache_root=None):
        self.context, self.reduction = context, reduction
        self.cache_root = cache_root
        self.selections = {}
        self.slot_groups = {}

    def register(self, selection):
        self.selections.setdefault(selection.rows, []).append(selection)

    def register_slots(self, choice, merge):
        self.slot_groups.setdefault(choice.geometry, []).append((choice, merge))

    @cached_property
    def supports_local_slots(self):
        return self.supports_local_slots_rows(4)

    def supports_local_slots_rows(self, rows):
        cache = self.__dict__.setdefault("_supports_local_slots_cache", {})
        if rows not in cache:
            from .local_slots import supports_local_slots

            cache[rows] = supports_local_slots(self.context, rows=rows)
        return cache[rows]

    def _tune_selections(self, session):
        report = []
        coordinator = self.context.coordinator
        device = self.context.shards.index.device
        graphs, compiled = {}, {}
        with trial_session(session, device=device, coordinator=coordinator) as trials:
            fixtures = {rows: _Fixture(rows, self.context, self.reduction, trials, self.selections[rows][0].alternatives)
                        for rows in sorted(self.selections)}
            trials.tune(show_progress=False)
            for rows, fixture in fixtures.items():
                for target in self.selections[rows]:
                    for kind in fixture.selection.alternatives:
                        measured = tuple((role, plan_identity(plan)) for role, plan in fixture.selection.plans(kind))
                        actual = tuple((role, plan_identity(plan)) for role, plan in target.plans(kind))
                        if measured != actual:
                            raise ValueError("candidate trial plans differ from the model's prepared kernels")
            forwards = {f"{kind}{rows}": forward for rows, fixture in fixtures.items()
                        for kind, forward in fixture.forwards.items()}
            signatures = {f"{kind}{rows}": GraphSignature("decode", 1, rows)
                          for rows, fixture in fixtures.items() for kind in fixture.forwards}
            for fixture in fixtures.values():
                fixture.produce(0)
            try:
                with cuda_device_context(device):
                    pool = torch.cuda.graph_pool_handle()
                graphs, compiled = capture_forwards(forwards, signatures, session=trials, device=device,
                    stream=torch.cuda.Stream(device=device), pool=pool,
                    coordinator=coordinator, report_catalog=False, cache_root=self.cache_root, retain_forwards=True,
                    compile_options=pdl_compile_options(device))
                with (
                    trials._tuning_clocks(),
                    composition_race_session(trials, coordinator=coordinator, cache_policy="warm") as race_session,
                ):
                    for rows, fixture in fixtures.items():
                        for index in range(len(fixture.patterns)):
                            fixture.produce(index)
                            torch.cuda.synchronize(device)
                            coordinator.barrier(f"selection reference {rows}.{index}", coordinator.ranks)
                            compiled[f"replicated{rows}"]()
                            torch.cuda.synchronize(device)
                            fixture.expected.append(fixture.output.clone())
                        candidates = {}
                        for kind in fixture.forwards:
                            forward = compiled[f"{kind}{rows}"]
                            producers = tuple(partial(fixture.produce, index) for index in range(3))
                            call = PreparedCall(run=forward, output=fixture.output,
                                produce=producers[0], benchmark_producers=producers,
                                reset=partial(fixture.output.fill_, -91), validate=fixture.validate,
                                owners=(fixture,), capture_safe=True, benchmark_repetitions=8)
                            candidates[kind] = PreparedComposition(forward, fixture.selection.plans(kind), call)
                        chosen = race_compositions(candidates, operation="candidate-selection",
                            geometry=dict(rows=rows, world_size=self.context.shards.world, local_topk=2048, output_topk=2048),
                            numerics="exact-fp32-words-ordered-ties",
                            workload=dict(version=3, seeds=(101,102,103), counts=(256,8192,32768),
                                          partial_last=True, counted_owner=True),
                            default="replicated", session=trials, coordinator=coordinator,
                            cache_policy="warm", resident_bytes=fixture.nbytes, race_session=race_session)
                        fixture.produce(3)
                        torch.cuda.synchronize(device)
                        coordinator.barrier(f"selection holdout {rows}", coordinator.ranks)
                        compiled[f"{chosen['implementation']}{rows}"]()
                        torch.cuda.synchronize(device)
                        fixture.validate()
                        for selection in self.selections[rows]:
                            selection.bind(chosen["implementation"])
                        report.append(dict(rows=rows, **chosen))
            finally:
                if graphs:
                    reset_captured_graphs(graphs, drain_device=device)
                for forward in compiled.values():
                    forward.retire_after_capture()
                graphs.clear()
                compiled.clear()
                forwards.clear()
                for fixture in fixtures.values():
                    fixture.expected.clear()
                    fixture.values.clear()
                fixtures.clear()
        return report

    def tune(self, session, *, transient=None):
        if not self.selections and not self.slot_groups:
            return []
        from contextlib import nullcontext
        import gc
        scope = nullcontext if transient is None else transient
        index = getattr(self.context.shards, "index", None)
        device = None if index is None else index.device
        report = []
        if self.selections:
            with scope():
                report.extend(self._tune_selections(session))
                gc.collect()
                with cuda_device_context(device):
                    torch.cuda.empty_cache()
            gc.collect()
            with cuda_device_context(device):
                torch.cuda.empty_cache()
        if self.slot_groups:
            from .slot_tuning import tune_local_slots

            report.extend(tune_local_slots(self, session, transient=scope))
            gc.collect()
            with cuda_device_context(device):
                torch.cuda.empty_cache()
        return report
