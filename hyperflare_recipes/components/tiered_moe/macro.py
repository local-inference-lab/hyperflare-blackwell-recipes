# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Bound P8 weight lifetimes independently of the tile's BF16 reduction order."""

import math

import torch

from hyperflare_recipes.components.trellis_prefill import HIDDEN, ROUTES, STRIPE, layout

# During preparation the unbound P8 base tables point at the first slab.
GUARD = 64 << 20


def encoder_workspace(runtime, rows):
    """Reuse the rank workspace unless the decoder pool can supply a lease."""
    if runtime.lease is None:
        return runtime.encoder_workspace.views(rows)
    storage = runtime.lease.borrow(runtime, rows)
    residual, hidden, routed, lanes, scratch = storage.split(layout(rows))
    return (
        residual.view(torch.bfloat16).view(rows, 4, HIDDEN),
        hidden.view(torch.bfloat16).view(rows, HIDDEN),
        routed.view(torch.bfloat16).view(rows, HIDDEN),
        lanes, scratch,
    )


class Lease:
    """Save the live decoder prefix for one encoder pass, including partial slabs."""

    def __init__(self, shadow, *, bypass_bytes=0):
        self.shadow = shadow
        self.start = max(GUARD, bypass_bytes)
        self.end = self.start + shadow.numel()

    @classmethod
    def allocate(cls, storage, rows, *, bypass_bytes=0):
        size = sum(layout(rows))
        shadow = storage.host_allocate("trellis_decoder_snapshot", (size,), torch.uint8).device_view
        return cls(shadow, bypass_bytes=bypass_bytes)

    def view(self, pool):
        if pool.dtype != torch.uint8 or pool.numel() < self.end:
            raise ValueError("decoder pool is too small for the prefill lease")
        return pool.view(-1)[self.start:self.end]

    def borrow(self, runtime, rows):
        sizes = layout(rows)
        storage = self.view(runtime.device_pool)[:sum(sizes)]
        _snapshot(
            self.shadow[:sum(sizes)], storage, runtime.init_status, runtime.dir_meta,
            runtime.control_tensor, runtime.device_completions, runtime.comp_slot_expected, runtime.cache_dir,
        )
        return storage

    def restore(self, runtime, rows, dependency):
        size = sum(layout(rows))
        _restore(
            self.view(runtime.device_pool)[:size], self.shadow[:size], runtime.init_status,
            runtime.dir_meta, dependency, runtime.cache_dir,
        )


@torch.library.custom_op("flare::trellis_snapshot_decoder", mutates_args=("snapshot", "directory"))
def _snapshot(
    snapshot: torch.Tensor, src: torch.Tensor, status: torch.Tensor, directory: torch.Tensor,
    control: torch.Tensor, completions: torch.Tensor, expected: torch.Tensor, cache: str,
) -> None:
    from .ops import _kernel_mod

    mod = _kernel_mod(cache)
    mod.stream_drain(control, completions, expected, directory)
    mod.stream_copy(snapshot, src, status, directory)


@_snapshot.register_fake
def _snapshot_meta(snapshot, src, status, directory, control, completions, expected, cache):
    torch._check(src.shape == snapshot.shape)
    torch._check(completions.shape == expected.shape)


@torch.library.custom_op("flare::trellis_restore_decoder", mutates_args=("dst", "directory"))
def _restore(
    dst: torch.Tensor, snapshot: torch.Tensor, status: torch.Tensor, directory: torch.Tensor,
    dependency: torch.Tensor, cache: str,
) -> None:
    from .ops import _kernel_mod

    _kernel_mod(cache).stream_copy(dst, snapshot, status, directory)


@_restore.register_fake
def _restore_meta(dst, snapshot, status, directory, dependency, cache):
    torch._check(dst.shape == snapshot.shape)


def stripe_rows(tokens):
    return math.gcd(tokens, STRIPE)


def _variant(handle, rows):
    from b12x.preparation.types import plan_from_handle

    state = plan_from_handle(handle)._prepared.state
    return state.for_tokens(rows) if hasattr(state, "for_tokens") else state


def _runtime(variant):
    attachment = variant.attachment
    return (attachment.require_live() if hasattr(attachment, "require_live") else attachment).runtime


@torch.library.custom_op("flare::trellis_collect_fc2", mutates_args=("scratch", "lanes", "seen"))
def collect(
    source: torch.Tensor, ids: torch.Tensor, selected: torch.Tensor, weights: torch.Tensor,
    base13: torch.Tensor, base2: torch.Tensor, scratch: torch.Tensor, lanes: torch.Tensor, seen: torch.Tensor,
    rows: int, handle: int, cache: str,
) -> None:
    from .ops import _kernel_mod

    variant = _variant(handle, rows)
    p8 = _runtime(variant)
    mod = _kernel_mod(cache)
    if base13.data_ptr() != p8.w13_expert_base_upload.data_ptr() or base2.data_ptr() != p8.w2_expert_base.data_ptr():
        raise RuntimeError("P8 must read the address tables published by the streaming planner")
    for start in range(0, source.shape[0], rows):
        span = slice(start, start + rows)
        partial, half = p8.run_routed_fc1_fc2(
            weights[span], selected[span], scratch=scratch, x=source[span], config=variant.config,
            reserve_sms=int(getattr(variant, "reserve_sms", 0)), prepacked_input=False,
        )
        mod.stream_collect(ids[span], selected[span], partial, lanes[span], seen[span], half)


@collect.register_fake
def _collect_meta(source, ids, selected, weights, base13, base2, scratch, lanes, seen, rows, handle, cache):
    torch._check(source.shape[0] % rows == 0)
    torch._check(ids.shape == selected.shape == weights.shape == seen.shape)


@torch.library.custom_op("flare::trellis_reduce_fc2", mutates_args=("out", "groups"))
def reduce_fc2(
    lanes: torch.Tensor, ids: torch.Tensor, hits: torch.Tensor, seen: torch.Tensor, weights: torch.Tensor,
    valid: torch.Tensor | None, scales: torch.Tensor, out: torch.Tensor, groups: torch.Tensor,
    tile: int, width: int, direct: bool, cache: str,
) -> None:
    from .ops import _kernel_mod

    mod = _kernel_mod(cache)
    mod.stream_groups(ids, hits, valid, groups, tile, width, direct)
    mod.stream_reduce(lanes, groups, seen, weights, scales, out, lanes.shape[1] == HIDDEN * ROUTES * 2)


@reduce_fc2.register_fake
def _reduce_meta(lanes, ids, hits, seen, weights, valid, scales, out, groups, tile, width, direct, cache):
    torch._check(out.shape == (ids.shape[0], HIDDEN))
    torch._check(ids.shape == groups.shape == hits.shape == seen.shape == weights.shape)


class Stream:
    def __init__(self, staged, rows, *, session, macro):
        from ignition.preparation.tuning import register_finalizer

        self.rows = rows
        self.handle = staged.plan.handle

        def finalize():
            from b12x.moe._shared.p8.plan import p8_scratch_layout_for

            variant = _variant(self.handle, rows)
            p8 = _runtime(variant)
            spec = p8.launch_spec(variant.config)
            plan = p8_scratch_layout_for(spec, rows)
            self.scratch_bytes = plan.nbytes
            self.row_bytes = plan.region("route_output").nbytes // rows
            if (
                not p8.full_coupled or not p8.deterministic_output
                or not callable(getattr(p8, "run_routed_fc1_fc2", None))
                or self.row_bytes not in (ROUTES * HIDDEN * 2, ROUTES * HIDDEN * 4)
                or (macro and (self.row_bytes != ROUTES * HIDDEN * 2 or self.scratch_bytes > layout(rows)[-1]))
            ):
                raise ValueError("streaming requires deterministic P8 FC2 lanes and a compact grouped macro plan")

        register_finalizer(session, finalize)

    def allocate(self, source, borrowed):
        if borrowed is not None:
            out, lanes, scratch = borrowed
            if lanes.numel() != source.shape[0] * self.row_bytes or scratch.numel() < self.scratch_bytes:
                raise ValueError("invalid P8 decoder lease")
        else:
            out = torch.empty_like(source)
            lanes = torch.empty(source.shape[0] * self.row_bytes, dtype=torch.uint8, device=source.device)
            scratch = torch.empty(self.scratch_bytes, dtype=torch.uint8, device=source.device)
        return out, lanes.view(-1, self.row_bytes), scratch
