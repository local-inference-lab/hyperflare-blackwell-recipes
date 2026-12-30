# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 continuation maintenance and request-state resets."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.maintenance import PreparedMaintenance as StateMaintenance
from ignition.components.sampling import DeviceRequestState
from ignition.components.state import scatter_rows
from ignition.components.state_transfer import PreparedStateTransfer, StateCommands

from .pool import ContinuationPool
from .state import LAST_MROPE_POSITION_REGION, MROPE_DELTA_REGION


@triton.jit
def _clear_request_state_kernel(
    PoolConsumed,
    MropeDelta,
    ReqConsumed,
    StateSlots,
    ReqSlots,
    Active,
    MemoryCapacity,
    PCS: tl.constexpr,
    MDS: tl.constexpr,
    RCS: tl.constexpr,
    REQ_CAP: tl.constexpr,
    HAS_REQUESTS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    is_active = tl.load(Active + row) != 0
    state_slot = tl.load(StateSlots + row).to(tl.int64)
    state_limit = tl.load(MemoryCapacity).to(tl.int64)
    valid_state = is_active & (state_slot > 0) & (state_slot < state_limit)
    zero = tl.full((), 0, tl.int64)
    tl.store(PoolConsumed + state_slot * PCS, zero, valid_state)
    tl.store(MropeDelta + state_slot * MDS, zero, valid_state)
    if HAS_REQUESTS:
        req_slot = tl.load(ReqSlots + row).to(tl.int64)
        valid_req = is_active & (req_slot >= 0) & (req_slot < REQ_CAP)
        tl.store(ReqConsumed + req_slot * RCS, zero, valid_req)


def clear_request_state(
    pool: ContinuationPool,
    state_slots: torch.Tensor,
    active: torch.Tensor,
    *,
    requests: DeviceRequestState | None = None,
    request_slots: torch.Tensor | None = None,
    clear_last_hidden: bool = False,
    clear_swa_rings: bool = False,
) -> None:
    """Reset ``consumed_tokens`` and ``mrope_delta`` for active requests without touching inactive rows.

    Preserves reserved null slot 0 and honors ``pool.memory_capacity[0]`` for
    dynamically grown continuation storage. When ``requests`` and
    ``request_slots`` are supplied, also resets ``requests.consumed_tokens`` for
    active in-bounds request slots. Optionally clears ``last_hidden`` and
    ring-mode ``layer{idx}.loop1.latent`` regions inside ``state_pool``.
    """
    if (requests is None) != (request_slots is None):
        raise ValueError("clear_request_state requires both requests and request_slots when resetting request state")
    if state_slots.ndim != 1 or active.shape != state_slots.shape:
        raise ValueError("clear_request_state requires matching 1D state_slots and active tensors")
    rows = int(state_slots.numel())
    if rows == 0:
        return
    device = pool.backing.device
    if state_slots.device != device or active.device != device:
        raise ValueError("clear_request_state operands must reside on the pool device")
    if requests is not None:
        assert request_slots is not None
        if request_slots.shape != state_slots.shape or request_slots.device != device:
            raise ValueError("request_slots must match state_slots shape and pool device")
        if requests.consumed_tokens.device != device:
            raise ValueError("requests must reside on the pool device")

    state_i64 = state_slots.to(torch.int64).contiguous()
    active_i32 = active.to(torch.int32).contiguous()
    pool_consumed = pool.reserved_region("consumed_tokens")
    mrope_delta = pool.reserved_region(MROPE_DELTA_REGION)

    if pool.backing.is_cuda:
        has_requests = requests is not None
        req_consumed = requests.consumed_tokens if has_requests else pool_consumed.view(-1)
        req_slots_i64 = (
            request_slots.to(torch.int64).contiguous() if has_requests else state_i64
        )
        req_cap = requests.capacity if has_requests else 0
        torch.library.wrap_triton(_clear_request_state_kernel)[(rows,)](
            pool_consumed,
            mrope_delta,
            req_consumed,
            state_i64,
            req_slots_i64,
            active_i32,
            pool.memory_capacity,
            pool_consumed.stride(0),
            mrope_delta.stride(0),
            req_consumed.stride(0),
            req_cap,
            has_requests,
        )
    else:
        limit = int(pool.memory_capacity[0].item())
        active_bool = active_i32 != 0
        valid_state = active_bool & (state_i64 > 0) & (state_i64 < limit)
        if valid_state.any():
            selected = state_i64[valid_state]
            pool_consumed[selected] = 0
            mrope_delta[selected] = 0
        if requests is not None:
            assert request_slots is not None
            req_i64 = request_slots.to(torch.int64)
            valid_req = active_bool & (req_i64 >= 0) & (req_i64 < requests.capacity)
            if valid_req.any():
                requests.consumed_tokens[req_i64[valid_req]] = 0

    if clear_last_hidden:
        last_hidden = pool.reserved_region("last_hidden")
        zeros = torch.zeros((rows, last_hidden.shape[1]), dtype=last_hidden.dtype, device=device)
        scatter_rows(
            zeros,
            state_i64,
            last_hidden,
            active_i32,
            memory_capacity=pool.memory_capacity,
        )
    if any(region.name == LAST_MROPE_POSITION_REGION for region in pool.layout.regions):
        pos_zeros = torch.zeros((rows, 3), dtype=torch.int64, device=device)
        scatter_rows(
            pos_zeros,
            state_i64,
            pool.reserved_region(LAST_MROPE_POSITION_REGION),
            active_i32,
            memory_capacity=pool.memory_capacity,
        )

    if clear_swa_rings and not pool.paged_swa:
        loop_layers = sorted(pool.decoder.loop_layers)
        if loop_layers:
            ring_bytes = pool.layout.region(f"layer{loop_layers[0]}.loop1.latent").nbytes
            ring_zeros = torch.zeros((rows, ring_bytes), dtype=torch.uint8, device=device)
            for layer_idx in loop_layers:
                scatter_rows(
                    ring_zeros,
                    state_i64,
                    pool.reserved_region(f"layer{layer_idx}.loop1.latent"),
                    active_i32,
                    memory_capacity=pool.memory_capacity,
                )


class PreparedGlm54StateTransfer:
    """Wrap ``PreparedStateTransfer`` for GLM-5.4 partial pages and continuation rows.

    Ring-mode cycle-1 ``SWA=128`` banks live directly inside ``state_pool``
    (``layer{idx}.loop1.latent``) so ``PreparedStateTransfer`` atomically
    zeroes, snapshots, and restores them across Helios's dynamically grown
    ``STATE_ROWS`` capacity without a separate slot-bounded ring transfer.
    """

    def __init__(
        self,
        pool: ContinuationPool,
        commands: StateCommands,
        tables: torch.Tensor,
        *,
        state_rows: torch.Tensor,
        requests: DeviceRequestState,
        page_tokens: int | None = None,
        draft_tables: torch.Tensor | None = None,
    ):
        resolved_page_tokens = pool.page_tokens if page_tokens is None else page_tokens
        if resolved_page_tokens != pool.page_tokens:
            raise ValueError(
                f"GLM-5.4 state transfer page_tokens ({resolved_page_tokens}) disagrees with pool ({pool.page_tokens})"
            )
        excluded_regions = tuple(
            region.name
            for region in pool.layout.regions
            if draft_tables is None and region.name.startswith("draft.")
        )
        self.pool = pool
        self.commands = commands
        self.state_rows = state_rows
        self.paged = PreparedStateTransfer(
            pool,
            commands,
            tables,
            pages=pool.partial_pages(),
            page_tokens=resolved_page_tokens,
            state_rows=state_rows,
            requests=requests,
            trailing_pages=() if draft_tables is None else pool.draft_pages(),
            trailing_tables=draft_tables,
            excluded_regions=excluded_regions,
        )

    def prepare(self) -> None:
        self.paged.prepare()

    def validate(self) -> None:
        self.paged.validate()

    def apply(self) -> None:
        self.paged.apply()


class PreparedMaintenance:
    """GLM-5.4 continuation init, restore, and snapshot transitions with rank agreement."""

    def __init__(
        self,
        mode: str,
        requests: DeviceRequestState,
        pool: ContinuationPool,
        commands: StateCommands,
        inputs,
        records,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        *,
        runtime,
        coordinator,
        session,
        name: str,
        capacity: int = 4,
        admission_buffers=None,
        draft_tables: torch.Tensor | None = None,
        page_tokens: int | None = None,
    ):
        self.pool = pool
        self.commands = commands
        self.tables = inputs.page_tables
        self.draft_tables = draft_tables
        self.requests = requests
        self.state_rows = inputs.request_state_rows
        self.page_tokens = pool.page_tokens if page_tokens is None else page_tokens
        transfer = self._transfer()
        if mode == "snapshot":
            slots, epochs, count = inputs.row_slot_ids, inputs.row_generations, inputs.live_rows
        elif admission_buffers is not None:
            slots, epochs, count = (
                admission_buffers.admission_slots,
                admission_buffers.admission_generations,
                admission_buffers.admission_count,
            )
        else:
            raise ValueError("GLM-5.4 init and restore require request admission buffers")
        self.state = StateMaintenance(
            mode,
            requests,
            transfer,
            slots,
            epochs,
            count,
            records,
            frame,
            sequence,
            world_size=1 if runtime is None else runtime.world_size,
            capacity=capacity,
            admission_buffers=admission_buffers,
        )
        self.state.prepare()
        self.validation = PreparedAllReduce(
            self.state.validation_input,
            self.state.validation_sum,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=f"{name}.validation",
        )
        self.state.functional()
        self.validation.functional(session=session)

    def _transfer(self) -> PreparedGlm54StateTransfer:
        return PreparedGlm54StateTransfer(
            self.pool,
            self.commands,
            self.tables,
            state_rows=self.state_rows,
            requests=self.requests,
            page_tokens=self.page_tokens,
            draft_tables=self.draft_tables,
        )

    def rebind_pages(self, pages=None) -> None:
        """Rebuild partial-page transfers after KV pool replacement."""
        del pages
        self.state.transfer = self._transfer()
        self.state.transfer.prepare()

    def __call__(self) -> None:
        validation, admission_errors = self.state.validate()
        self.state.apply(self.validation(validation), admission_errors=admission_errors)


__all__ = [
    "PreparedGlm54StateTransfer",
    "PreparedMaintenance",
    "clear_request_state",
]
