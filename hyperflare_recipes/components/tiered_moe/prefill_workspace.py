# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Use the start of the P8 expert pool for prefill graph allocations."""

from contextlib import contextmanager

import torch

from .macro import GUARD


# During export, placeholder weights can read [0, GUARD). During serving,
# the expert pool starts at offset zero and the staging ring follows the
# last resident. Cap it below full residency so every expert has a RAM copy.
# Directory startup keeps the lowest ranked residents of all layers in this range.
CAPACITY = 2 << 30
END = GUARD + CAPACITY
_ALLOWED = {
    "flare::tiered_moe_trellis_tiled_plan",
    "flare::tiered_moe_trellis_tiled_wave_prepare",
    "flare::tiered_moe_add_bf16_if_active",
}
_PLAN = "flare::tiered_moe_trellis_tiled_plan"
_WAVE = "flare::tiered_moe_trellis_tiled_wave_prepare"


def pool_bounds(config, layout, unit, minimum, maximum):
    # A rate class can leave less than one slab unused before the ring.
    staging = max(config.s_active_max, config.top_k * 8) * layout.max_slab_bytes
    required = END + staging + layout.max_slab_bytes
    lower = max(minimum, (required + unit - 1) // unit)
    upper = min(maximum, (layout.total_model_bytes - 1) // unit)
    if lower > upper:
        raise ValueError("TrellisMX pool cannot separate prefill workspace and staging slots")
    return lower, upper


def select(signatures, compiled, names):
    """Use graph metadata, including packed and non-MTP variants, on every rank."""
    result = set()
    for name in names:
        signature = signatures[name]
        if signature.kind not in ("prefill", "terminal_prefill"):
            continue
        if max(signature.token_capacity, signature.prefill_capacity, signature.packed_token_capacity) < 1024:
            continue
        sizes = getattr(compiled.get(name), "capture_allocation_sizes", ())
        if not sizes or max(sizes) > CAPACITY:
            raise ValueError(f"missing or oversized prefill workspace plan for {name}")
        result.add(name)
    return result


def verify_tiled_calls(forward):
    """Only tiled prefill issues its cold loads exclusively to the bypass ring."""
    stages = (forward.templates[stage.template_key] for stage in forward.stages) if hasattr(
        forward, "stages"
    ) else (forward,)
    tiled = set()
    for stage in stages:
        invocations = getattr(getattr(stage, "backend", None), "invocations", None)
        if invocations is None:
            raise ValueError("prefill capture requires inspectable compiled stages")
        for call in invocations:
            schema = getattr(call.target, "_schema", None)
            name = getattr(schema, "name", "")
            if name.startswith("flare::tiered_moe_"):
                if name not in _ALLOWED:
                    raise ValueError(f"unsafe transfer operation in prefill workspace graph: {name}")
                tiled.add(name)
    if not {_PLAN, _WAVE} <= tiled:
        raise ValueError("prefill workspace requires tiled TrellisMX expert loads")


class PrefillWorkspace:
    """Keep the backing tensor and allocator alive for the lifetime of the captured pool."""

    select = staticmethod(select)

    def __init__(self, runtime):
        from .ops import _kernel_mod

        self.module = _kernel_mod(runtime.cache_dir)
        self.storage = runtime.device_pool.view(-1)[GUARD:END]
        if self.storage.numel() != CAPACITY:
            raise ValueError("insufficient backed bytes in prefill workspace")
        self.drain = (
            runtime.control_tensor, runtime.device_completions, runtime.comp_slot_expected, runtime.dir_meta,
        )
        self.release = (
            runtime.dir_meta, runtime.vram_slot_byte_off, runtime.rate_slabs, END, runtime.vram_slot,
            runtime.inflight_slot, runtime.inflight_is_bypass, runtime.inflight_n_cmds, runtime.vram_owner,
            runtime.vram_last_use, runtime.vram_pin_step, runtime.vram_slot_comp, runtime.vram_slot_cookie,
            runtime.vram_slot_n_cmds, runtime.vram_slot_needs_unpack,
        )
        self.allocator = torch.cuda.memory.CUDAPluggableAllocator(
            self.module.__file__, "flare_prefill_allocate", "flare_prefill_free",
        )
        self.pool = torch.cuda.MemPool(self.allocator.allocator())
        self.used = 0
        self.failed = False

    def overlaps(self, address, size):
        start = self.storage.data_ptr()
        return address < start + self.storage.numel() and address + size > start

    def copy(self, dst, src, non_blocking=False):
        # Helios instantiates the graph before mapping DEVICE_POOL. A memcpy
        # node can then classify its device address as host memory. A kernel
        # resolves both addresses at replay, after the mappings are live.
        if (dst.is_cuda and src.device == dst.device and dst.dtype == src.dtype
                and dst.shape == src.shape and dst.is_contiguous() and src.is_contiguous()
                and (self.overlaps(src.data_ptr(), src.nbytes) or self.overlaps(dst.data_ptr(), dst.nbytes))):
            data = src.view(-1).view(torch.uint8)
            # A bytewise identity preserves NaN payloads and signed zero.
            torch.bitwise_or(data, data, out=dst.view(-1).view(torch.uint8))
            return dst
        return dst.copy_(src, non_blocking=non_blocking)

    def verify_graph(self, graph):
        """Catch implicit copies and new lowerings before publishing the graph."""
        from cuda.bindings import driver

        def check(result):
            status, *values = result
            if status != driver.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"failed to inspect prefill graph: {status}")
            return values

        handle = driver.CUgraph(graph.raw_cuda_graph())
        _, count = check(driver.cuGraphGetNodes(handle))
        nodes, _ = check(driver.cuGraphGetNodes(handle, count))
        for node in nodes:
            kind, = check(driver.cuGraphNodeGetType(node))
            if kind != driver.CUgraphNodeType.CU_GRAPH_NODE_TYPE_MEMCPY:
                continue
            params, = check(driver.cuGraphMemcpyNodeGetParams(node))
            if params.Height != 1 or params.Depth != 1:
                raise ValueError("unsupported multidimensional prefill copy")
            src = int(params.srcDevice) + params.srcXInBytes
            dst = int(params.dstDevice) + params.dstXInBytes
            if self.overlaps(src, params.WidthInBytes) or self.overlaps(dst, params.WidthInBytes):
                raise ValueError("prefill graph contains a memcpy using the dynamic workspace")

    @contextmanager
    def capture(self, forward):
        if self.failed:
            raise RuntimeError("cannot reuse a failed prefill capture")
        verify_tiled_calls(forward)
        self.failed = True
        self.module.begin_workspace(self.storage, self.used)
        try:
            # Both kernels become predecessors of the first model operation.
            # No preload, demand or idle refill can be launched by this graph.
            self.module.stream_drain(*self.drain)
            self.module.stream_release_prefix(*self.release)
            yield
        finally:
            used = self.module.end_workspace()
        if not 0 < used <= CAPACITY or used < self.used:
            raise RuntimeError("invalid capture workspace allocation")
        self.used = used
        self.failed = False
