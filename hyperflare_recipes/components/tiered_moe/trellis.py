# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Direct decode for the hybrid, coupled TrellisMX sidecar."""

import torch

from ..trellis_moe_kernel import initialize


@torch.library.custom_op("flare::trellis_experts", mutates_args=("scratch", "output"))
def _project(
    source: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor,
    pool: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor, rates: torch.Tensor,
    up: torch.Tensor, down: torch.Tensor, rotations: torch.Tensor,
    resident_ids: torch.Tensor | None, saved: torch.Tensor | None,
    scratch: torch.Tensor, output: torch.Tensor, save: bool, cache_dir: str,
    tiles: torch.Tensor | None = None, pool_bytes: torch.Tensor | None = None,
    arrivals: torch.Tensor | None = None, groups: torch.Tensor | None = None, world_size: int = 1,
    derived: bool = False,
) -> None:
    initialize(cache_dir, source.device.index, world_size, derived).run(
        source, ids, weights, pool, w13, w2, rates, up, down, rotations,
        resident_ids, saved, scratch, output, save, tiles, pool_bytes, arrivals, groups,
    )


@_project.register_fake
def _fake_project(
    source, ids, weights, pool, w13, w2, rates, up, down, rotations,
    resident_ids, saved, scratch, output, save, cache_dir, tiles=None, pool_bytes=None, arrivals=None, groups=None,
    world_size=1, derived=False,
) -> None:
    pass


def validate_layout(p8) -> None:
    if not (
        p8 is not None and p8.world_size in (1, 2) and p8.full_coupled and p8.deterministic_output
        and p8.external_stream_pool and p8.per_expert_rates and p8.csf_inline_scales
        and p8.alphabet == "hybrid" and set(p8.rate_set) <= {"k2", "p25", "k3", "k4"}
        and p8.swiglu_limit == 10 and p8.scale_component is not None
        and (p8.hidden, p8.intermediate, p8.experts, p8.topk) == (5120, 2304 // p8.world_size, 384, 6)
        and p8.w2_stream is p8.w13_stream
    ):
        raise ValueError("--fuse-trellis-experts needs coupled hybrid P8 with inline scales, "
                         "TP1 or TP2 offload, 5120 inputs, 2304 global intermediates, 384 experts and top-6 routing")


class PreparedTrellisExperts:
    """The wait rewrites word offsets; load pool and table views from the bound layer on each call."""

    def __init__(self, p8, rows, cache_dir, *, pool_bytes: torch.Tensor | None = None):
        validate_layout(p8)
        if not 1 <= rows <= 64:
            raise ValueError("TrellisMX direct projection accepts 1 to 64 input rows")
        self.p8 = p8
        self.pool_bytes = pool_bytes
        self.cache_dir = cache_dir
        self.rows = rows
        self.derived = getattr(p8, "w13_derived", None) is not None
        module = initialize(cache_dir, p8.w13_stream.device.index, p8.world_size, self.derived)
        self.nbytes = module.scratch_bytes(rows)
        self.single_nbytes = module.single_scratch_bytes(rows)
        self.grouped_nbytes = module.single_scratch_bytes(rows, True)

    def __call__(self, source, ids, weights, *, save=False, resident_ids=None, saved=None, tiles=None,
                 arrivals=None, groups=None, accumulator=None):
        p8 = self.p8
        if arrivals is None:
            if self.rows > 16:
                raise ValueError("TrellisMX projections above 16 rows require arrivals")
            w13, w2, table = p8.w13_expert_base_upload, p8.w2_expert_base, None
            size = self.nbytes
        else:
            w13, w2, table = arrivals
            if table is None:
                raise ValueError("Expected TrellisMX arrival descriptors")
            w13 = w13.view(-1)
            size = self.single_nbytes if groups is None else self.grouped_nbytes
        scratch = torch.empty(size, dtype=torch.uint8, device=source.device)
        if groups is not None:
            if arrivals is None or accumulator is None:
                raise ValueError("Grouped TrellisMX projection requires arrivals and an accumulator")
            out = accumulator
        elif save:
            out = torch.empty((self.rows, 6, 5120), dtype=torch.float32, device=source.device)
        else:
            out = torch.empty((self.rows, 5120), dtype=torch.bfloat16, device=source.device)
        _project(
            source, ids, weights, p8.w13_stream, w13, w2,
            p8.expert_rate, p8.w13_derived if self.derived else p8.w13_sfb,
            p8.w2_derived if self.derived else p8.w2_sfb, p8.scale_component_packed,
            resident_ids, saved, scratch, out, save, self.cache_dir, tiles, self.pool_bytes, table, groups, p8.world_size,
            self.derived,
        )
        return out
