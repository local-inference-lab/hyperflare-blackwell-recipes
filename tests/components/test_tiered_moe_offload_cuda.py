# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA integration tests for the 3-tier MoE offload and ShadowRecurDepthAttn kernels."""

from __future__ import annotations

import os
import struct
import threading
import time

import pytest
import torch

if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
    pytest.skip("set FLARE_RUN_CUDA_TESTS=1 to run CUDA tiered MoE kernel tests", allow_module_level=True)

from ignition.preparation.storage_views import MappedHostAllocation
from hyperflare_recipes.components.tiered_moe_kernel import initialize as init_tiered_kernel

ABI_VERSION = 1
OPCODE_DISK_TO_HOST = 1
OPCODE_HOST_TO_DEV = 2
OPCODE_DISK_TO_DEV = 3
OPCODE_DEV_TO_HOST = 5
PRIO_DEMAND = 0
PRIO_PREFETCH = 1
PRIO_WARM = 2
STATE_RUNNING = 1
STATE_STOPPED = 2
FLAG_DEVICE_COMPLETIONS = 1 << 0
BOUNCE_HOST_OFFSET = (1 << 64) - 1

HEADER_FMT = "<IIIIIIQQQQQ"  # Cache line 0 (0..64)
CMD_FMT = "<IIIIQQQQQQ"  # 64 bytes


class _HostTransferWorker:
    """In-process host worker implementing Helios AsyncTransfer ABI v1 for CUDA kernel tests."""

    def __init__(
        self,
        *,
        control: MappedHostAllocation,
        device_pool: torch.Tensor,
        device_completions: torch.Tensor,
        disk_slabs: torch.Tensor,
        host_pool_bytes: int,
        ring_capacity: int,
        completion_slots: int,
        use_device_completions: bool,
    ) -> None:
        self.control = control
        self.host_buf = control.host_view.numpy()
        self.device_pool = device_pool
        self.device_completions = device_completions
        self.disk_slabs = disk_slabs.contiguous().cpu().pin_memory()
        self.host_pool = torch.zeros((max(host_pool_bytes, 4096),), dtype=torch.uint8, pin_memory=True)
        self._signal_buf = torch.zeros((1,), dtype=torch.int64, pin_memory=True)
        self.ring_capacity = ring_capacity
        self.completion_slots = completion_slots
        self.use_device_completions = use_device_completions
        self.device = device_pool.device
        self.commands_seen: list[tuple[int, int, int, int]] = []
        self.command_meta: list[tuple[int, int, int, int, int]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

        flags = FLAG_DEVICE_COMPLETIONS if use_device_completions else 0
        struct.pack_into(
            HEADER_FMT,
            self.host_buf,
            0,
            ABI_VERSION,
            flags,
            ring_capacity,
            completion_slots,
            int(disk_slabs.shape[0]),
            4096,
            device_pool.data_ptr(),
            device_pool.numel() * device_pool.element_size(),
            host_pool_bytes,
            device_completions.data_ptr() if use_device_completions else 0,
            0,
        )
        struct.pack_into("<Q", self.host_buf, 64, 0)  # cmd_tail
        struct.pack_into("<Q", self.host_buf, 72, 1)  # active_epoch
        struct.pack_into("<QII", self.host_buf, 128, 0, STATE_RUNNING, 0)  # cmd_head, worker_state, last_error

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        struct.pack_into("<I", self.host_buf, 136, STATE_STOPPED)
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def wait_idle(self, timeout_s: float = 2.0) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            (tail,) = struct.unpack_from("<Q", self.host_buf, 64)
            (head,) = struct.unpack_from("<Q", self.host_buf, 128)
            if head >= tail:
                return
            time.sleep(0.0005)
        raise TimeoutError("host worker did not drain queued commands in time")

    def _run(self) -> None:
        torch.cuda.set_device(self.device)
        copy_stream = torch.cuda.Stream(device=self.device)
        head = 0
        mask = self.ring_capacity - 1
        comp_offset = 256 + self.ring_capacity * 64
        flat_dev = self.device_pool.view(-1)

        while not self._stop.is_set():
            (tail,) = struct.unpack_from("<Q", self.host_buf, 64)
            if head == tail:
                time.sleep(0.0001)
                continue
            while head < tail:
                slot_off = 256 + (head & mask) * 64
                (
                    opcode,
                    _prio,
                    extent_id,
                    comp_slot,
                    host_off,
                    dev_off,
                    nbytes,
                    _epoch,
                    signal_value,
                    _res,
                ) = struct.unpack_from(CMD_FMT, self.host_buf, slot_off)
                self.commands_seen.append((opcode, extent_id, host_off, dev_off))
                self.command_meta.append((opcode, _prio, comp_slot, signal_value, _res))

                if opcode == OPCODE_DISK_TO_HOST:
                    self.host_pool[host_off : host_off + nbytes].copy_(self.disk_slabs[extent_id, :nbytes])
                elif opcode == OPCODE_HOST_TO_DEV:
                    with torch.cuda.stream(copy_stream):
                        flat_dev[dev_off : dev_off + nbytes].copy_(
                            self.host_pool[host_off : host_off + nbytes], non_blocking=True,
                        )
                    copy_stream.synchronize()
                elif opcode == OPCODE_DISK_TO_DEV:
                    src = self.disk_slabs[extent_id, :nbytes]
                    if host_off != BOUNCE_HOST_OFFSET:
                        self.host_pool[host_off : host_off + nbytes].copy_(src)
                    with torch.cuda.stream(copy_stream):
                        flat_dev[dev_off : dev_off + nbytes].copy_(src, non_blocking=True)
                    copy_stream.synchronize()
                elif opcode == OPCODE_DEV_TO_HOST:
                    with torch.cuda.stream(copy_stream):
                        self.host_pool[host_off : host_off + nbytes].copy_(
                            flat_dev[dev_off : dev_off + nbytes], non_blocking=True,
                        )
                    copy_stream.synchronize()

                if self.use_device_completions:
                    self._signal_buf[0] = signal_value
                    with torch.cuda.stream(copy_stream):
                        self.device_completions[comp_slot : comp_slot + 1].copy_(self._signal_buf, non_blocking=True)
                    copy_stream.synchronize()
                else:
                    struct.pack_into("<Q", self.host_buf, comp_offset + comp_slot * 8, signal_value)

                head += 1
                struct.pack_into("<Q", self.host_buf, 128, head)


def _alloc_harness(
    *,
    device: torch.device,
    L: int,
    E: int,
    slab_bytes: int,
    vram_slots: int,
    s_active: int,
    ring_capacity: int = 64,
    completion_slots: int = 256,
):
    total_exp = L * E
    control_bytes = 256 + ring_capacity * 64 + completion_slots * 8
    control = MappedHostAllocation((control_bytes,), torch.uint8, device)
    control.host_view.zero_()
    device_pool = torch.zeros((vram_slots, slab_bytes), dtype=torch.uint8, device=device)
    dev_comp = torch.zeros((completion_slots,), dtype=torch.int64, device=device)
    dir_meta = torch.zeros((16 + 4 * L,), dtype=torch.int64, device=device)
    status_out = torch.full((1,), -1, dtype=torch.int32, device=device)

    layer_weights = torch.full((L,), 1.0 / L, dtype=torch.float32, device=device)
    priority_order = torch.arange(E, dtype=torch.int32, device=device).unsqueeze(0).expand(L, E).contiguous()

    state = [
        control.device_view,
        dev_comp,
        dir_meta,
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),   # vram_slot
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),   # ram_slot
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),   # inflight_slot
        torch.zeros((total_exp,), dtype=torch.int32, device=device),      # inflight_is_bypass
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),   # inflight_comp
        torch.zeros((total_exp,), dtype=torch.int64, device=device),      # inflight_cookie
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),   # ram_inflight_slot
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),   # ram_inflight_comp
        torch.zeros((total_exp,), dtype=torch.int64, device=device),      # ram_inflight_cookie
        torch.zeros((total_exp,), dtype=torch.int32, device=device),      # admit_score
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),   # vram_owner
        torch.zeros((total_exp,), dtype=torch.int64, device=device),      # vram_last_use
        torch.zeros((total_exp,), dtype=torch.int64, device=device),      # vram_pin_step
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),   # vram_slot_comp
        torch.zeros((total_exp,), dtype=torch.int64, device=device),      # vram_slot_cookie
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),   # ram_owner
        torch.zeros((total_exp,), dtype=torch.int64, device=device),      # ram_last_use
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),   # ram_slot_comp
        torch.zeros((total_exp,), dtype=torch.int64, device=device),      # ram_slot_cookie
    ]
    active = [
        torch.zeros((1,), dtype=torch.int32, device=device),
        torch.zeros((s_active,), dtype=torch.int32, device=device),
        torch.zeros((s_active,), dtype=torch.int32, device=device),
        torch.full((s_active,), -1, dtype=torch.int32, device=device),
        torch.zeros((s_active,), dtype=torch.int64, device=device),
    ]
    return control, device_pool, status_out, layer_weights, priority_order, state, active


def _assert_gathered_matches(
    *,
    layer: int,
    E: int,
    active_count: int,
    active_ids: list[int],
    disk_slabs: torch.Tensor,
    layer_scales: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    staging: list[torch.Tensor],
    b_w1: int,
    b_w2: int,
    b_w1s: int,
    b_w2s: int,
) -> None:
    stg_w1, stg_w2, stg_w1s, stg_w2s, stg_a1g, stg_w1a, stg_a2g, stg_w2a = [t.cpu() for t in staging]
    a1g, w1a, a2g, w2a = [t.cpu() for t in layer_scales]
    for u in range(active_count):
        e = active_ids[u]
        slab = disk_slabs[layer * E + e]
        assert torch.equal(stg_w1[u].reshape(-1), slab[0:b_w1])
        assert torch.equal(stg_w2[u].reshape(-1), slab[b_w1 : b_w1 + b_w2])
        assert torch.equal(stg_w1s[u].reshape(-1), slab[b_w1 + b_w2 : b_w1 + b_w2 + b_w1s])
        assert torch.equal(stg_w2s[u].reshape(-1), slab[b_w1 + b_w2 + b_w1s : b_w1 + b_w2 + b_w1s + b_w2s])
        assert stg_a1g[u].item() == a1g[e].item()
        assert stg_w1a[u].item() == w1a[e].item()
        assert stg_a2g[u].item() == a2g[e].item()
        assert stg_w2a[u].item() == w2a[e].item()


@pytest.fixture(scope="module")
def kernel_cache_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("tiered_moe_kernel_cache")


@pytest.fixture(scope="module")
def kernel_mod(kernel_cache_dir):
    return init_tiered_kernel(kernel_cache_dir)


def test_tiered_moe_cuda_non_live_noop_and_undersized_pool_rejection(kernel_mod):
    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)
    L, E, slab_bytes, s_active = 2, 8, 4096, 4
    control, device_pool, status_out, layer_weights, priority_order, state, active = _alloc_harness(
        device=device, L=L, E=E, slab_bytes=slab_bytes, vram_slots=2, s_active=s_active,
    )
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init(
                state[0], state[1], state[2], layer_weights, priority_order,
                *state[3:], status_out, L, E, slab_bytes, L * E, L * E, s_active, s_active,
            )
        compute_stream.synchronize()
        assert status_out.item() == 0
        assert state[2][0].item() == 0

        # Non-zero control headers with non-running worker states or incompatible ABI must fail
        # startup instead of being masked as the zeroed warmup no-op.
        for abi_val, worker_state in (
            (ABI_VERSION, 0),                  # Live Idle header before the host worker reaches Running.
            (ABI_VERSION, STATE_STOPPED),      # Live header after the host worker stops.
            (ABI_VERSION + 1, STATE_RUNNING),  # Incompatible ABI version.
            (0, STATE_RUNNING),                # Malformed zero ABI with non-zero state.
        ):
            status_out.fill_(-1)
            struct.pack_into(
                HEADER_FMT, control.host_view.numpy(), 0,
                abi_val, 0, 64, 256, L * E, 4096,
                device_pool.data_ptr(), L * E * slab_bytes, 0, 0, 0,
            )
            struct.pack_into("<QII", control.host_view.numpy(), 128, 0, worker_state, 0)
            with torch.cuda.stream(compute_stream):
                mod.tiered_moe_init(
                    state[0], state[1], state[2], layer_weights, priority_order,
                    *state[3:], status_out, L, E, slab_bytes, L * E, L * E, s_active, s_active,
                )
            compute_stream.synchronize()
            assert status_out.item() == 1
            assert state[2][0].item() == 0

        status_out.fill_(-1)
        struct.pack_into(
            HEADER_FMT, control.host_view.numpy(), 0,
            ABI_VERSION, 0, 64, 256, L * E, 4096,
            device_pool.data_ptr(), 2 * slab_bytes, 0, 0, 0,
        )
        struct.pack_into("<QII", control.host_view.numpy(), 128, 0, STATE_RUNNING, 0)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init(
                state[0], state[1], state[2], layer_weights, priority_order,
                *state[3:], status_out, L, E, slab_bytes, L * E, L * E, s_active, s_active,
            )
        compute_stream.synchronize()
        assert status_out.item() == 1
    finally:
        control.close()


@pytest.mark.parametrize("use_device_completions", [True, False])
def test_tiered_moe_cuda_end_to_end_3tier_decode_eviction_and_tiled_prefill(kernel_mod, use_device_completions):
    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)
    L, E = 2, 8
    b_w1, b_w2, b_w1s, b_w2s = 1024, 1024, 512, 512
    slab_bytes = 4096
    s_active = 4
    vram_slots = 8   # bypass_cap=4, persist_vram=4 -> vcap=[2, 2]
    ram_slots = 10   # exclusive partial -> rcap=[5, 5], VRAM=[0..1], RAM=[2..6], disk-only=[7]

    gen = torch.Generator().manual_seed(2026)
    disk_slabs = torch.randint(0, 256, (L * E, slab_bytes), dtype=torch.uint8, generator=gen)
    layer_scales = [
        tuple(torch.arange(E, dtype=torch.float32, device=device) + 100.0 * l + 10.0 * k for k in range(4))
        for l in range(L)
    ]

    control, device_pool, status_out, layer_weights, priority_order, state, active = _alloc_harness(
        device=device, L=L, E=E, slab_bytes=slab_bytes, vram_slots=vram_slots, s_active=s_active,
    )
    staging = [
        torch.zeros((s_active, b_w1), dtype=torch.uint8, device=device),
        torch.zeros((s_active, b_w2), dtype=torch.uint8, device=device),
        torch.zeros((s_active, b_w1s), dtype=torch.uint8, device=device),
        torch.zeros((s_active, b_w2s), dtype=torch.uint8, device=device),
        torch.zeros((s_active,), dtype=torch.float32, device=device),
        torch.zeros((s_active,), dtype=torch.float32, device=device),
        torch.zeros((s_active,), dtype=torch.float32, device=device),
        torch.zeros((s_active,), dtype=torch.float32, device=device),
    ]
    worker = _HostTransferWorker(
        control=control,
        device_pool=device_pool,
        device_completions=state[1],
        disk_slabs=disk_slabs,
        host_pool_bytes=ram_slots * slab_bytes,
        ring_capacity=64,
        completion_slots=256,
        use_device_completions=use_device_completions,
    )
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init(
                state[0], state[1], state[2], layer_weights, priority_order,
                *state[3:], status_out, L, E, slab_bytes, L * E, L * E, s_active, s_active,
            )
        compute_stream.synchronize()
        assert status_out.item() == 0
        meta = state[2].cpu().tolist()
        assert meta[3] == vram_slots and meta[4] == ram_slots and meta[6] == 4 and meta[12] == 0
        assert (meta[17], meta[21]) == (2, 2)
        assert (meta[19], meta[23]) == (5, 5)
        vram_slot_l0 = state[3][:E].cpu().tolist()
        ram_slot_l0 = state[4][:E].cpu().tolist()
        assert all(s >= 0 for s in vram_slot_l0[:2]) and all(s == -1 for s in vram_slot_l0[2:])
        assert all(s == -1 for s in ram_slot_l0[:2])
        assert all(s >= 0 for s in ram_slot_l0[2:7]) and ram_slot_l0[7] == -1

        def run_step(
            layer: int, route_ids_list: list[list[int]], valid_tokens: int | None,
            tile_start: int = -1, tile_end: int = -1,
        ):
            r_ids = torch.tensor(route_ids_list, dtype=torch.int32, device=device)
            r_wts = torch.full(r_ids.shape, 0.5, dtype=torch.float32, device=device)
            nv = None if valid_tokens is None else torch.tensor([valid_tokens], dtype=torch.int32, device=device)
            out_ids = torch.full_like(r_ids, -1)
            out_wts = torch.full_like(r_wts, -1.0)
            with torch.cuda.stream(compute_stream):
                mod.tiered_moe_demand_and_remap(
                    *state, r_ids, r_wts, nv, out_ids, out_wts, *active,
                    layer, E, s_active, tile_start, tile_end,
                )
                mod.tiered_moe_wait_and_gather(
                    state[0], state[1], state[2], device_pool,
                    state[3], state[4], state[5], state[6],
                    state[9], state[10],
                    state[13], state[16], state[18], state[20],
                    *active, *staging, *layer_scales[layer],
                    layer, E, slab_bytes, b_w1, b_w2, b_w1s, b_w2s,
                )
            compute_stream.synchronize()
            u = active[0].item()
            e_ids = active[1][:u].cpu().tolist()
            _assert_gathered_matches(
                layer=layer, E=E, active_count=u, active_ids=e_ids,
                disk_slabs=disk_slabs, layer_scales=layer_scales[layer],
                staging=staging, b_w1=b_w1, b_w2=b_w2, b_w1s=b_w1s, b_w2s=b_w2s,
            )
            return out_ids.cpu(), out_wts.cpu(), u, e_ids

        cmds_before = len(worker.commands_seen)
        out_ids, out_wts, u, e_ids = run_step(0, [[0, 1], [6, 7]], valid_tokens=1)
        assert len(worker.commands_seen) == cmds_before
        assert u == 2 and e_ids == [0, 1]
        assert out_ids[0].tolist() == [0, 1]
        assert out_wts[0].tolist() == [0.5, 0.5]
        assert out_wts[1].tolist() == [0.0, 0.0]

        cmds_before = len(worker.commands_seen)
        _, _, u, e_ids = run_step(0, [[2, 0]], valid_tokens=1)
        assert u == 2 and set(e_ids) == {2, 0}
        new_cmds = worker.commands_seen[cmds_before:]
        assert len(new_cmds) == 1 and new_cmds[0][0] == OPCODE_HOST_TO_DEV and new_cmds[0][1] == 2
        assert state[3][2].item() == -1

        cmds_before = len(worker.commands_seen)
        run_step(0, [[2, 0]], valid_tokens=1)
        new_cmds = worker.commands_seen[cmds_before:]
        assert len(new_cmds) == 1 and new_cmds[0][0] == OPCODE_HOST_TO_DEV and new_cmds[0][1] == 2
        assert state[3][2].item() >= 0
        assert state[3][0].item() >= 0 and state[3][1].item() == -1

        cmds_before = len(worker.commands_seen)
        run_step(0, [[2, 0]], valid_tokens=1)
        assert len(worker.commands_seen) == cmds_before

        cmds_before = len(worker.commands_seen)
        run_step(0, [[6, 7]], valid_tokens=1)
        new_cmds = worker.commands_seen[cmds_before:]
        assert len(new_cmds) == 2
        by_ext = {ext: (op, h_off) for op, ext, h_off, _ in new_cmds}
        assert by_ext[6][0] == OPCODE_HOST_TO_DEV
        assert by_ext[7][0] == OPCODE_DISK_TO_DEV and by_ext[7][1] != BOUNCE_HOST_OFFSET
        assert state[4][6].item() >= 0 and state[4][7].item() >= 0

        vram_before = state[3][:E].cpu().tolist()
        ram_before = state[4][:E].cpu().tolist()
        prefill_routes = [[(t * 2) % E, (t * 2 + 1) % E] for t in range(16)]
        for tile_start in range(0, E, s_active):
            tile_end = min(E, tile_start + s_active)
            out_ids, out_wts, u, e_ids = run_step(
                0, prefill_routes, valid_tokens=16, tile_start=tile_start, tile_end=tile_end,
            )
            assert u == s_active and e_ids == list(range(tile_start, tile_end))
        assert state[3][:E].cpu().tolist() == vram_before
        assert state[4][:E].cpu().tolist() == ram_before
    finally:
        worker.stop()
        control.close()


def test_tiered_moe_cuda_full_resident_fast_path(kernel_mod):
    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)
    L, E = 2, 4
    b_w1, b_w2, b_w1s, b_w2s = 1024, 1024, 512, 512
    slab_bytes = 4096
    s_active = 4

    gen = torch.Generator().manual_seed(99)
    disk_slabs = torch.randint(0, 256, (L * E, slab_bytes), dtype=torch.uint8, generator=gen)
    layer_scales = tuple(torch.arange(E, dtype=torch.float32, device=device) + 5.0 * k for k in range(4))

    control, device_pool, status_out, layer_weights, priority_order, state, active = _alloc_harness(
        device=device, L=L, E=E, slab_bytes=slab_bytes, vram_slots=L * E, s_active=s_active,
    )
    staging = [
        torch.zeros((s_active, b_w1), dtype=torch.uint8, device=device),
        torch.zeros((s_active, b_w2), dtype=torch.uint8, device=device),
        torch.zeros((s_active, b_w1s), dtype=torch.uint8, device=device),
        torch.zeros((s_active, b_w2s), dtype=torch.uint8, device=device),
        torch.zeros((s_active,), dtype=torch.float32, device=device),
        torch.zeros((s_active,), dtype=torch.float32, device=device),
        torch.zeros((s_active,), dtype=torch.float32, device=device),
        torch.zeros((s_active,), dtype=torch.float32, device=device),
    ]
    worker = _HostTransferWorker(
        control=control,
        device_pool=device_pool,
        device_completions=state[1],
        disk_slabs=disk_slabs,
        host_pool_bytes=0,
        ring_capacity=64,
        completion_slots=256,
        use_device_completions=True,
    )
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init(
                state[0], state[1], state[2], layer_weights, priority_order,
                *state[3:], status_out, L, E, slab_bytes, L * E, L * E, s_active, s_active,
            )
        compute_stream.synchronize()
        assert status_out.item() == 0
        assert state[2][12].item() == 1

        cmds_after_init = len(worker.commands_seen)
        r_ids = torch.tensor([[3, 1], [0, 2]], dtype=torch.int32, device=device)
        r_wts = torch.full_like(r_ids, 0.5, dtype=torch.float32)
        out_ids = torch.zeros_like(r_ids)
        out_wts = torch.zeros_like(r_wts)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_demand_and_remap(
                *state, r_ids, r_wts, None, out_ids, out_wts, *active, 1, E, s_active, -1, -1,
            )
            mod.tiered_moe_wait_and_gather(
                state[0], state[1], state[2], device_pool,
                state[3], state[4], state[5], state[6],
                state[9], state[10],
                state[13], state[16], state[18], state[20],
                *active, *staging, *layer_scales,
                1, E, slab_bytes, b_w1, b_w2, b_w1s, b_w2s,
            )
        compute_stream.synchronize()
        assert len(worker.commands_seen) == cmds_after_init
        u = active[0].item()
        assert u == 4
        _assert_gathered_matches(
            layer=1, E=E, active_count=u, active_ids=active[1][:u].cpu().tolist(),
            disk_slabs=disk_slabs, layer_scales=layer_scales,
            staging=staging, b_w1=b_w1, b_w2=b_w2, b_w1s=b_w1s, b_w2s=b_w2s,
        )
    finally:
        worker.stop()
        control.close()


def test_tiered_moe_cuda_shadow_recur_embed_and_direct_prefetch(kernel_mod):
    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)
    L, E, H, D, R_in, E_dim, D_attn = 6, 16, 32, 32, 16, 16, 256
    slab_bytes = 4096
    s_active = 4
    vram_slots = 4 + L * 2   # bypass=4, persist vcap=2 per layer (experts 0, 1 in VRAM)
    ram_slots = L * 6        # inclusive RAM rcap=6 per layer (experts 0..5 in RAM, 6..15 disk-only)

    gen = torch.Generator().manual_seed(777)
    disk_slabs = torch.randint(0, 256, (L * E, slab_bytes), dtype=torch.uint8, generator=gen)
    control, device_pool, status_out, layer_weights, priority_order, state, _active = _alloc_harness(
        device=device, L=L, E=E, slab_bytes=slab_bytes, vram_slots=vram_slots, s_active=s_active,
        ring_capacity=128, completion_slots=512,
    )
    worker = _HostTransferWorker(
        control=control,
        device_pool=device_pool,
        device_completions=state[1],
        disk_slabs=disk_slabs,
        host_pool_bytes=ram_slots * slab_bytes,
        ring_capacity=128,
        completion_slots=512,
        use_device_completions=True,
    )
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init(
                state[0], state[1], state[2], layer_weights, priority_order,
                *state[3:], status_out, L, E, slab_bytes, L * E, L * E, s_active, s_active,
            )
        compute_stream.synchronize()
        assert status_out.item() == 0

        feat_scratch = torch.zeros((2, 8, D), dtype=torch.bfloat16, device=device)
        logits_scratch = torch.zeros((2 * 8 * E + 4 * 8 * D + 2 * 8 * 512,), dtype=torch.float32, device=device)
        shadow_state = torch.zeros((8, D), dtype=torch.float32, device=device)
        shadow_kv_cache = torch.zeros((L, 2, 8, D_attn), dtype=torch.float32, device=device)

        h_in = torch.ones((2, H), dtype=torch.bfloat16, device=device)
        route_ids = torch.tensor([[0, 1], [1, 2]], dtype=torch.int32, device=device)
        route_weights = torch.full((2, 2), 0.5, dtype=torch.float32, device=device)
        nv = torch.tensor([2], dtype=torch.int32, device=device)

        # Build 44 shared ShadowRecurDepthAttn tensors on GPU.
        shared_w = [
            torch.zeros((D, H), dtype=torch.bfloat16, device=device),         # 0: p_in
            torch.zeros((D, E_dim), dtype=torch.bfloat16, device=device),     # 1: e_up
            torch.ones((D,), dtype=torch.bfloat16, device=device),            # 2: gru_ns
            torch.ones((D,), dtype=torch.bfloat16, device=device),            # 3: gru_nu
            torch.zeros((D, 2 * D), dtype=torch.bfloat16, device=device),     # 4: gru_gz_w
            torch.zeros((D,), dtype=torch.bfloat16, device=device),           # 5: gru_gz_b
            torch.zeros((D, 2 * D), dtype=torch.bfloat16, device=device),     # 6: gru_gr_w
            torch.zeros((D,), dtype=torch.bfloat16, device=device),           # 7: gru_gr_b
            torch.zeros((D, 2 * D), dtype=torch.bfloat16, device=device),     # 8: gru_gc_w
            torch.zeros((D,), dtype=torch.bfloat16, device=device),           # 9: gru_gc_b
            torch.ones((D,), dtype=torch.bfloat16, device=device),            # 10: da_nw
            torch.zeros((D_attn, D), dtype=torch.bfloat16, device=device),    # 11: da_qw
            torch.zeros((2 * D_attn, D), dtype=torch.bfloat16, device=device),  # 12: da_kvw
            torch.zeros((D, D_attn), dtype=torch.bfloat16, device=device),    # 13: da_ow
        ]
        for _ in range(5):  # b0..b3 + nv
            shared_w.extend([
                torch.ones((D,), dtype=torch.bfloat16, device=device),        # nw
                torch.zeros((D, D), dtype=torch.bfloat16, device=device),     # gw
                torch.zeros((D,), dtype=torch.bfloat16, device=device),       # gb
                torch.zeros((D, D), dtype=torch.bfloat16, device=device),     # uw
                torch.zeros((D,), dtype=torch.bfloat16, device=device),       # ub
                torch.zeros((D, D), dtype=torch.bfloat16, device=device),     # dw
            ])
        assert len(shared_w) == 44

        lora_a = torch.zeros((R_in, H), dtype=torch.bfloat16, device=device)
        lora_b = torch.zeros((D, R_in), dtype=torch.bfloat16, device=device)
        p_in_b = torch.ones((D,), dtype=torch.bfloat16, device=device)
        e_emb = torch.zeros((E, E_dim), dtype=torch.bfloat16, device=device)
        film_g = torch.zeros((4, D), dtype=torch.bfloat16, device=device)
        film_b = torch.zeros((4, D), dtype=torch.bfloat16, device=device)
        nv_film_g = torch.zeros((D,), dtype=torch.bfloat16, device=device)
        nv_film_b = torch.zeros((D,), dtype=torch.bfloat16, device=device)

        # 1. Embed-Reshaper prefetches expert 3 (RAM->VRAM) and expert 8 (NVMe->RAM) for layer 0.
        fc1_w = torch.zeros((D, H), dtype=torch.bfloat16, device=device)
        fc1_b = torch.zeros((D,), dtype=torch.bfloat16, device=device)
        fc2_w = torch.zeros((E, D), dtype=torch.bfloat16, device=device)
        fc2_b = torch.full((E,), -5.0, dtype=torch.bfloat16, device=device)
        fc2_b[3] = 8.0
        fc2_b[8] = 8.0
        w_router_zero = torch.zeros((E, H), dtype=torch.bfloat16, device=device)

        cmds_before = len(worker.commands_seen)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_embed_prefetch(
                state[0], state[1], state[2],
                state[3], state[4],
                state[5], state[6], state[7], state[8],
                state[9], state[10], state[11],
                state[12],
                state[13], state[14], state[15], state[16], state[17],
                state[18], state[19], state[20], state[21],
                h_in, nv, feat_scratch, logits_scratch,
                fc1_w, fc1_b, fc2_w, fc2_b,
                w_router_zero, None,
                0, 4, 4, 2, 0, 48, 1.0, 2.0, 0.0, 1, 2,
            )
        compute_stream.synchronize()
        worker.wait_idle()
        embed_cmds = worker.commands_seen[cmds_before:]
        assert any(op == OPCODE_HOST_TO_DEV and ext == 3 for op, ext, _, _ in embed_cmds)
        assert any(op == OPCODE_DISK_TO_HOST and ext == 8 for op, ext, _, _ in embed_cmds)

        # 2. ShadowRecurDepthAttn runs layer 0 (init shadow_state + kv_cache[0]) and layer 1
        #    (cross-layer GRU update + causal depth attention over layers 0..1) and issues
        #    both DMA prefetch (RAM->VRAM at l+2) and NVMe warm (NVMe->RAM at l+4).
        q_dma_w = torch.zeros((E, D), dtype=torch.bfloat16, device=device)
        q_dma_b = torch.full((E,), -5.0, dtype=torch.bfloat16, device=device)
        q_dma_b[0] = 8.0  # already in VRAM; pairs with expert 4 so top_k_margin=2 threshold is +1.5
        q_dma_b[4] = 8.0  # in RAM -> triggers HOST_TO_DEV at target layer
        q_nvme_w = torch.zeros((E, D), dtype=torch.bfloat16, device=device)
        q_nvme_b = torch.full((E,), -5.0, dtype=torch.bfloat16, device=device)
        q_nvme_b[0] = 8.0
        q_nvme_b[10] = 8.0  # disk-only -> triggers DISK_TO_HOST at target layer

        for layer in (0, 1):
            tl_dma = layer + 2
            tl_nvme = layer + 4
            cmds_before = len(worker.commands_seen)
            with torch.cuda.stream(compute_stream):
                mod.tiered_moe_predict_shadow_recur_and_issue(
                    state[0], state[1], state[2],
                    state[3], state[4],
                    state[5], state[6], state[7], state[8],
                    state[9], state[10], state[11],
                    state[12],
                    state[13], state[14], state[15], state[16], state[17],
                    state[18], state[19], state[20], state[21],
                    h_in, route_ids, route_weights, nv,
                    feat_scratch, logits_scratch, shadow_state, shadow_kv_cache,
                    shared_w, lora_a, lora_b, p_in_b, e_emb, film_g, film_b,
                    w_router_zero, None, q_dma_w, q_dma_b,
                    layer, tl_dma, 4,
                    nv_film_g, nv_film_b, w_router_zero, None, q_nvme_w, q_nvme_b,
                    tl_nvme, 4,
                    2, 0, 48, 1.0, 1.0, 1.0, 2.0, 0.0, 2.0, 0.0, 1, 2,
                )
            compute_stream.synchronize()
            worker.wait_idle()
            step_cmds = worker.commands_seen[cmds_before:]
            assert any(op == OPCODE_HOST_TO_DEV and ext == tl_dma * E + 4 for op, ext, _, _ in step_cmds)
            assert any(op == OPCODE_DISK_TO_HOST and ext == tl_nvme * E + 10 for op, ext, _, _ in step_cmds)

        # 3. Direct zero-weight router projection issues DMA prefetch for layer 1 expert 5.
        w_router_direct = torch.full((E, H), -1.0, dtype=torch.bfloat16, device=device)
        w_router_direct[5, :] = 10.0
        cmds_before = len(worker.commands_seen)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_direct_prefetch(
                state[0], state[1], state[2],
                state[3], state[4],
                state[5], state[6], state[7], state[8],
                state[9], state[10], state[11],
                state[12],
                state[13], state[14], state[15], state[16], state[17],
                state[18], state[19], state[20], state[21],
                h_in, nv, logits_scratch,
                w_router_direct, None, 1, 4,
                None, None, -1, 0,
                2, 0, 48,
            )
        compute_stream.synchronize()
        worker.wait_idle()
        direct_cmds = worker.commands_seen[cmds_before:]
        assert any(op == OPCODE_HOST_TO_DEV and ext == 1 * E + 5 for op, ext, _, _ in direct_cmds)

        # 4. sqrtsoftplus router scoring (mode=2, DeepSeek V4.1 Flash) computes sqrt(softplus(x)) + bias
        #    and issues DMA prefetch for RAM-resident expert 3 on layer 4.
        w_router_sp = torch.zeros((E, H), dtype=torch.bfloat16, device=device)
        bias_sp = torch.full((E,), -2.0, dtype=torch.float32, device=device)
        bias_sp[3] = 6.0  # in RAM -> triggers HOST_TO_DEV at layer 4
        cmds_before = len(worker.commands_seen)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_direct_prefetch(
                state[0], state[1], state[2],
                state[3], state[4],
                state[5], state[6], state[7], state[8],
                state[9], state[10], state[11],
                state[12],
                state[13], state[14], state[15], state[16], state[17],
                state[18], state[19], state[20], state[21],
                h_in, nv, logits_scratch,
                w_router_sp, bias_sp, 4, 4,
                None, None, -1, 0,
                2, 2, 48,
            )
        compute_stream.synchronize()
        worker.wait_idle()
        import math
        expected_sp_3 = math.sqrt(math.log(2.0)) + 6.0
        assert abs(float(logits_scratch[3].item()) - expected_sp_3) < 1e-4
        sp_cmds = worker.commands_seen[cmds_before:]
        assert any(op == OPCODE_HOST_TO_DEV and ext == 4 * E + 3 for op, ext, _, _ in sp_cmds)
    finally:
        worker.stop()
        control.close()


def test_tiered_moe_cuda_mxfp4_packer_and_b12x_exact_parity(tmp_path, kernel_cache_dir):
    """Pack real b12x MXFP4 QMMA_REPACKED experts (DeepSeek V4.1 Flash layout) and verify exact numerical parity."""
    from b12x.moe import fused_moe as moe
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.components.moe import PreparedRoutedExperts
    from hyperflare_recipes.components.tiered_moe_offload import (
        TieredExpertExtentPacker,
        TieredMoeConfig,
        TieredMoeRuntime,
    )

    device = torch.device("cuda:0")
    L, E, H, I_local, top_k = 2, 16, 512, 256, 4
    T = 4
    torch.manual_seed(42)

    plan = moe.plan_weights(
        source=moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w31"),
        activation=moe.ActivationSpec(
            mode="a8", nonlinearity="silu", io_dtype=torch.bfloat16, swiglu_limit=10.0,
        ),
        geometry=moe.MoEGeometry(num_experts=E, hidden_size=H, intermediate_size=I_local),
    )

    ref_experts = []
    for _ in range(L):
        packed = moe.PackedWeights(
            w13=torch.randint(0, 256, (E, 2 * I_local, H // 2), dtype=torch.uint8, device=device),
            w2=torch.randint(0, 256, (E, H, I_local // 2), dtype=torch.uint8, device=device),
            w13_block_scales=torch.randint(120, 132, (E, 2 * I_local, H // 32), dtype=torch.uint8, device=device),
            w2_block_scales=torch.randint(120, 132, (E, H, I_local // 32), dtype=torch.uint8, device=device),
            w13_global_scales=torch.ones(E, dtype=torch.float32, device=device),
            w2_global_scales=torch.ones(E, dtype=torch.float32, device=device),
        )
        ref_experts.append(moe.prepare_weights(plan=plan, weights=packed))

    cfg = TieredMoeConfig(
        num_layers=L, num_experts=E, hidden_size=H, intermediate_size=I_local, top_k=top_k,
        extents_dir=tmp_path / "mxfp4_ext", predictor_mode="none",
        s_active_decode=16, s_active_prefill=16, router_score_mode="sqrtsoftplus",
        rank=1, world_size=2,
    )
    packer = TieredExpertExtentPacker(cfg)
    scales = [packer.ingest_layer(l, ref_experts[l], device=device) for l in range(L)]

    routers = tuple(torch.randn((E, H), dtype=torch.bfloat16, device=device) * 0.05 for _ in range(L))
    biases = tuple(torch.zeros((E,), dtype=torch.float32, device=device) for _ in range(L))
    rt = TieredMoeRuntime(
        cfg, packer, router_weights=routers, router_biases=biases,
        device=device, kernel_cache=kernel_cache_dir, core_storage=None,
    )
    # Build backing slab tensor from the serialized segments so _HostTransferWorker serves real packed slabs.
    slab_bytes = rt.layout.slab_bytes
    seg_raw = [p.read_bytes() for p in rt.seg_paths]
    dir_raw = rt.dir_path.read_bytes()
    disk_slabs = torch.empty((L * E, slab_bytes), dtype=torch.uint8)
    for idx in range(L * E):
        seg_idx, _rsv, off, nb = struct.unpack_from("<IIQQ", dir_raw, idx * 24)
        disk_slabs[idx, :nb].copy_(torch.frombuffer(bytearray(seg_raw[seg_idx][off : off + nb]), dtype=torch.uint8))

    # Populate control header for a 3-tier split (bypass=16 + 8 persistent VRAM slots, 16 RAM slots -> forces misses!).
    vram_slots = min(rt.device_pool.shape[0], 24)
    ram_slots = 16
    worker = _HostTransferWorker(
        control=rt.control_region,
        device_pool=rt.device_pool[:vram_slots],
        device_completions=rt.device_completions,
        disk_slabs=disk_slabs,
        host_pool_bytes=ram_slots * slab_bytes,
        ring_capacity=cfg.ring_capacity,
        completion_slots=cfg.completion_slots,
        use_device_completions=True,
    )
    compute_stream = torch.cuda.Stream(device=device)
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            rt.mod.tiered_moe_init(
                rt.control_tensor, rt.device_completions, rt.dir_meta,
                rt.layer_weights, rt.priority_order,
                rt.vram_slot, rt.ram_slot,
                rt.inflight_slot, rt.inflight_is_bypass, rt.inflight_comp, rt.inflight_cookie,
                rt.ram_inflight_slot, rt.ram_inflight_comp, rt.ram_inflight_cookie,
                rt.admit_score,
                rt.vram_owner, rt.vram_last_use, rt.vram_pin_step, rt.vram_slot_comp, rt.vram_slot_cookie,
                rt.ram_owner, rt.ram_last_use, rt.ram_slot_comp, rt.ram_slot_cookie,
                rt.init_status,
                L, E, slab_bytes, rt.max_vram_slots, rt.max_ram_slots, 16, 16,
            )
        compute_stream.synchronize()
        assert int(rt.init_status.item()) == 0

        x = torch.randn((T, H), dtype=torch.bfloat16, device=device)
        ids = torch.tensor([[0, 3, 9, 15], [1, 4, 10, 14], [2, 5, 11, 13], [0, 7, 12, 15]], dtype=torch.int32, device=device)
        wts = torch.full((T, top_k), 1.5 / top_k, dtype=torch.float32, device=device)
        out_ref = torch.empty((T, H), dtype=torch.bfloat16, device=device)
        out_off = torch.empty((T, H), dtype=torch.bfloat16, device=device)

        with RecordedPreparationSession(
            device=device,
            checkpoint="mxfp4-offload-parity",
            workload_schema="mxfp4-offload",
            numerical_policy="default",
            autotune_effort="off",
        ) as session:
            arena = ScratchArena(device)
            session.register_scratch(arena)
            ref_ops = [
                PreparedRoutedExperts(
                    x, ref_experts[l], ids, wts, out_ref, session=session, name=f"ref_l{l}", workspace=arena,
                ).functional(session=session)
                for l in range(L)
            ]
            off_ops = [
                PreparedRoutedExperts(
                    x, scales[l], ids, wts, out_off, session=session, name=f"off_l{l}", workspace=arena,
                ).functional(session=session)
                for l in range(L)
            ]
            session.tune(show_progress=False)
            session.freeze()

            for l in range(L):
                with torch.cuda.stream(compute_stream):
                    y_ref = ref_ops[l](x, ids, wts)
                    y_off = off_ops[l](x, ids, wts)
                compute_stream.synchronize()
                u = int(rt.active_count.item())
                eids = rt.active_expert_ids[:u].cpu().tolist()
                impl = ref_experts[l]._impl
                # Verify bit-exact 3-tier slab contents across VRAM, RAM, and Disk tiers.
                if rt.stg_w1 is not None:
                    for i, e in enumerate(eids):
                        assert torch.equal(rt.stg_w1[i], impl.w1_fp4[e])
                        assert torch.equal(rt.stg_w2[i], impl.w2_fp4[e])
                        assert torch.equal(rt.stg_w1s[i], impl.w1_blockscale[e])
                        assert torch.equal(rt.stg_w2s[i], impl.w2_blockscale[e])
                else:
                    # Direct-pool W4A8 decode skips staging allocation; verify slabs directly in device_pool.
                    slots = rt.gather_src_slots[:u].cpu().tolist()
                    b_w1 = impl.w1_fp4[0].numel() * impl.w1_fp4.element_size()
                    b_w2 = impl.w2_fp4[0].numel() * impl.w2_fp4.element_size()
                    b_w1s = impl.w1_blockscale[0].numel() * impl.w1_blockscale.element_size()
                    b_w2s = impl.w2_blockscale[0].numel() * impl.w2_blockscale.element_size()
                    pool_2d = rt.device_pool.view(-1, rt.slab_bytes)
                    for slot, e in zip(slots, eids):
                        slab = pool_2d[slot]
                        assert torch.equal(slab[:b_w1].view(impl.w1_fp4[e].dtype).view_as(impl.w1_fp4[e]), impl.w1_fp4[e])
                        assert torch.equal(slab[b_w1:b_w1 + b_w2].view(impl.w2_fp4[e].dtype).view_as(impl.w2_fp4[e]), impl.w2_fp4[e])
                        assert torch.equal(slab[b_w1 + b_w2:b_w1 + b_w2 + b_w1s].view(impl.w1_blockscale[e].dtype).view_as(impl.w1_blockscale[e]), impl.w1_blockscale[e])
                        assert torch.equal(slab[b_w1 + b_w2 + b_w1s:b_w1 + b_w2 + b_w1s + b_w2s].view(impl.w2_blockscale[e].dtype).view_as(impl.w2_blockscale[e]), impl.w2_blockscale[e])
                # Single-slot routing isolates cross-expert atomicAdd order -> exact 0.0 bit-parity on all 4 slots.
                for k in range(top_k):
                    wts_single = torch.zeros_like(wts)
                    wts_single[:, k] = wts[:, k]
                    with torch.cuda.stream(compute_stream):
                        y_ref_1 = ref_ops[l](x, ids, wts_single)
                        y_off_1 = off_ops[l](x, ids, wts_single)
                    compute_stream.synchronize()
                    assert torch.equal(y_off_1, y_ref_1), f"layer {l} slot {k} single-expert MXFP4 mismatch"
                # Full top_k=4 routing matches within BF16 cross-expert atomicAdd reduction order.
                rel_l2 = (y_off.float() - y_ref.float()).norm() / y_ref.float().norm().clamp_min(1e-6)
                assert float(rel_l2.item()) < 5e-3, f"layer {l} MXFP4 rel_l2={rel_l2.item():.6f}"
                assert off_ops[l].accepts_prequant_mxfp8 == ref_ops[l].accepts_prequant_mxfp8
    finally:
        worker.stop()
        rt.close()


def test_tiered_moe_cuda_w4a16_mxfp4_situ_packer_and_b12x_exact_parity(tmp_path, kernel_cache_dir):
    """Pack real b12x W4A16 MXFP4 SiTU experts (Kimi K3.1 Pro TP8 layout) and verify exact numerical parity."""
    from b12x.moe import fused_moe as moe
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.components.moe import PreparedRoutedExperts
    from hyperflare_recipes.components.tiered_moe_offload import (
        TieredExpertExtentPacker,
        TieredMoeConfig,
        TieredMoeRuntime,
    )

    device = torch.device("cuda:0")
    L, E, H_decoder, H_expert, I_local, top_k = 2, 16, 7168, 3584, 384, 4
    T = 4
    torch.manual_seed(137)

    plan = moe.plan_weights(
        source=moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w31"),
        activation=moe.ActivationSpec(mode="a16", nonlinearity="situ", io_dtype=torch.bfloat16),
        geometry=moe.MoEGeometry(num_experts=E, hidden_size=H_expert, intermediate_size=I_local),
        constraints=moe.WeightPlanConstraints(scale_compression=None),
    )

    ref_experts = []
    for _ in range(L):
        packed = moe.PackedWeights(
            w13=torch.randint(0, 256, (E, 2 * I_local, H_expert // 2), dtype=torch.uint8, device=device),
            w2=torch.randint(0, 256, (E, H_expert, I_local // 2), dtype=torch.uint8, device=device),
            w13_block_scales=torch.randint(120, 132, (E, 2 * I_local, H_expert // 32), dtype=torch.uint8, device=device),
            w2_block_scales=torch.randint(120, 132, (E, H_expert, I_local // 32), dtype=torch.uint8, device=device),
            w13_global_scales=torch.ones(E, dtype=torch.float32, device=device),
            w2_global_scales=torch.ones(E, dtype=torch.float32, device=device),
        )
        ref_experts.append(moe.prepare_weights(plan=plan, weights=packed))

    cfg = TieredMoeConfig(
        num_layers=L, num_experts=E, hidden_size=H_decoder, intermediate_size=I_local, top_k=top_k,
        extents_dir=tmp_path / "kimi31_w4a16_ext", predictor_mode="none",
        s_active_decode=16, s_active_prefill=16, router_score_mode="sigmoid",
        rank=3, world_size=8,
    )
    packer = TieredExpertExtentPacker(cfg)
    scales = [packer.ingest_layer(l, ref_experts[l], device=device) for l in range(L)]

    # Verify predictor_mode="none" works cleanly with empty router_weights=() (no replicated routers).
    rt = TieredMoeRuntime(
        cfg, packer, router_weights=(), router_biases=None,
        device=device, kernel_cache=kernel_cache_dir, core_storage=None,
    )
    assert rt.layout.slab_bytes == 2_195_456
    assert rt.stg_rep_workspace is not None
    assert any(ptr == rt.stg_rep_workspace.data_ptr() for ptr, _ in rt.zero_ranges())

    slab_bytes = rt.layout.slab_bytes
    seg_raw = [p.read_bytes() for p in rt.seg_paths]
    dir_raw = rt.dir_path.read_bytes()
    disk_slabs = torch.empty((L * E, slab_bytes), dtype=torch.uint8)
    for idx in range(L * E):
        seg_idx, _rsv, off, nb = struct.unpack_from("<IIQQ", dir_raw, idx * 24)
        disk_slabs[idx, :nb].copy_(torch.frombuffer(bytearray(seg_raw[seg_idx][off : off + nb]), dtype=torch.uint8))

    vram_slots = min(rt.device_pool.shape[0], 24)
    ram_slots = 16
    worker = _HostTransferWorker(
        control=rt.control_region,
        device_pool=rt.device_pool[:vram_slots],
        device_completions=rt.device_completions,
        disk_slabs=disk_slabs,
        host_pool_bytes=ram_slots * slab_bytes,
        ring_capacity=cfg.ring_capacity,
        completion_slots=cfg.completion_slots,
        use_device_completions=True,
    )
    compute_stream = torch.cuda.Stream(device=device)
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            rt.mod.tiered_moe_init(
                rt.control_tensor, rt.device_completions, rt.dir_meta,
                rt.layer_weights, rt.priority_order,
                rt.vram_slot, rt.ram_slot,
                rt.inflight_slot, rt.inflight_is_bypass, rt.inflight_comp, rt.inflight_cookie,
                rt.ram_inflight_slot, rt.ram_inflight_comp, rt.ram_inflight_cookie,
                rt.admit_score,
                rt.vram_owner, rt.vram_last_use, rt.vram_pin_step, rt.vram_slot_comp, rt.vram_slot_cookie,
                rt.ram_owner, rt.ram_last_use, rt.ram_slot_comp, rt.ram_slot_cookie,
                rt.init_status,
                L, E, slab_bytes, rt.max_vram_slots, rt.max_ram_slots, 16, 16,
            )
        compute_stream.synchronize()
        assert int(rt.init_status.item()) == 0

        latent = torch.randn((T, H_expert), dtype=torch.bfloat16, device=device) * 0.1
        dec_hidden = torch.randn((T, H_decoder), dtype=torch.bfloat16, device=device) * 0.1
        ids = torch.tensor([[0, 3, 9, 15], [1, 4, 10, 14], [2, 5, 11, 13], [0, 7, 12, 15]], dtype=torch.int32, device=device)
        wts = torch.full((T, top_k), 1.0 / top_k, dtype=torch.float32, device=device)
        out_ref = torch.empty((T, H_expert), dtype=torch.bfloat16, device=device)
        out_off = torch.empty((T, H_expert), dtype=torch.bfloat16, device=device)

        with RecordedPreparationSession(
            device=device,
            checkpoint="w4a16-mxfp4-situ-offload-parity",
            workload_schema="w4a16-offload",
            numerical_policy="default",
            autotune_effort="off",
        ) as session:
            arena = ScratchArena(device)
            session.register_scratch(arena)
            ref_ops = [
                PreparedRoutedExperts(
                    latent, ref_experts[l], ids, wts, out_ref,
                    session=session, name=f"ref_w4a16_l{l}", workspace=arena, reserve_sms=4,
                ).functional(session=session)
                for l in range(L)
            ]
            off_ops = [
                PreparedRoutedExperts(
                    latent, scales[l], ids, wts, out_off,
                    session=session, name=f"off_w4a16_l{l}", workspace=arena, reserve_sms=4,
                ).functional(session=session)
                for l in range(L)
            ]
            session.tune(show_progress=False)
            session.freeze()

            for l in range(L):
                with torch.cuda.stream(compute_stream):
                    y_ref = ref_ops[l](latent, ids, wts)
                    y_off = off_ops[l](latent, ids, wts, predictor_hidden=dec_hidden)
                compute_stream.synchronize()
                u = int(rt.active_count.item())
                eids = rt.active_expert_ids[:u].cpu().tolist()
                impl = ref_experts[l]._impl
                for i, e in enumerate(eids):
                    assert torch.equal(rt.stg_w1[i], impl.w1_fp4[e])
                    assert torch.equal(rt.stg_w2[i], impl.w2_fp4[e])
                    assert torch.equal(rt.stg_w1s[i], impl.w1_blockscale[e])
                    assert torch.equal(rt.stg_w2s[i], impl.w2_blockscale[e])
                for k in range(top_k):
                    wts_single = torch.zeros_like(wts)
                    wts_single[:, k] = wts[:, k]
                    with torch.cuda.stream(compute_stream):
                        y_ref_1 = ref_ops[l](latent, ids, wts_single)
                        y_off_1 = off_ops[l](latent, ids, wts_single, predictor_hidden=dec_hidden)
                    compute_stream.synchronize()
                    assert torch.equal(y_off_1, y_ref_1), f"layer {l} slot {k} single-expert W4A16 mismatch"
                rel_l2 = (y_off.float() - y_ref.float()).norm() / y_ref.float().norm().clamp_min(1e-6)
                assert float(rel_l2.item()) < 5e-3, f"layer {l} W4A16 rel_l2={rel_l2.item():.6f}"

            # Verify TorchInductor AOT compilation succeeds with float8_e8m0fnu block scales
            # (both direct decode and tiled prefill).
            from ignition.preparation.aot import aot_forward
            from ignition.runtime_patches import apply as apply_runtime_patches

            apply_runtime_patches()
            assert rt.staging_tensors[2].dtype == torch.uint8
            assert rt.staging_tensors[3].dtype == torch.uint8
            assert rt.stg_w1s.dtype == torch.float8_e8m0fnu
            assert rt.stg_w2s.dtype == torch.float8_e8m0fnu

            def _compiled_decode():
                return off_ops[0](latent, ids, wts, predictor_hidden=dec_hidden)

            compiled = aot_forward(_compiled_decode)
            with torch.cuda.stream(compute_stream):
                y_aot = compiled(_compiled_decode)
                y_eager = off_ops[0](latent, ids, wts, predictor_hidden=dec_hidden)
            compute_stream.synchronize()
            aot_rel_l2 = (y_aot.float() - y_eager.float()).norm() / y_eager.float().norm().clamp_min(1e-6)
            assert float(aot_rel_l2.item()) < 5e-3, f"AOT decode mismatch rel_l2={aot_rel_l2.item():.6f}"
    finally:
        worker.stop()
        rt.close()


def test_tiered_moe_cuda_exclusive_disjoint_ram_and_bypass_prefetch(kernel_mod):
    """Verify priority-ordered exclusive RAM, strictly disjoint eviction, and zero-eviction bypass prefetch."""
    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)
    L, E = 2, 64
    b_w1, b_w2, b_w1s, b_w2s = 1024, 1024, 512, 512
    slab_bytes = 4096
    s_active = 64  # bypass_cap = 64 triggers zero-eviction bypass prefetch
    # Persist VRAM = 48 (vcap=[32, 16] with 2:1 layer_weights), total RAM = 24 (exclusive: rcap=[16, 8]).
    vram_slots = s_active + 48
    ram_slots = 24

    gen = torch.Generator().manual_seed(31415)
    disk_slabs = torch.randint(0, 256, (L * E, slab_bytes), dtype=torch.uint8, generator=gen)
    layer_scales = [
        tuple(torch.arange(E, dtype=torch.float32, device=device) + 100.0 * l + 10.0 * k for k in range(4))
        for l in range(L)
    ]

    control, device_pool, status_out, layer_weights, priority_order, state, active = _alloc_harness(
        device=device, L=L, E=E, slab_bytes=slab_bytes, vram_slots=vram_slots, s_active=s_active,
        ring_capacity=128, completion_slots=512,
    )
    layer_weights.copy_(torch.tensor([2.0 / 3.0, 1.0 / 3.0], dtype=torch.float32, device=device))
    staging = [
        torch.zeros((s_active, b_w1), dtype=torch.uint8, device=device),
        torch.zeros((s_active, b_w2), dtype=torch.uint8, device=device),
        torch.zeros((s_active, b_w1s), dtype=torch.uint8, device=device),
        torch.zeros((s_active, b_w2s), dtype=torch.uint8, device=device),
        torch.zeros((s_active,), dtype=torch.float32, device=device),
        torch.zeros((s_active,), dtype=torch.float32, device=device),
        torch.zeros((s_active,), dtype=torch.float32, device=device),
        torch.zeros((s_active,), dtype=torch.float32, device=device),
    ]
    worker = _HostTransferWorker(
        control=control,
        device_pool=device_pool,
        device_completions=state[1],
        disk_slabs=disk_slabs,
        host_pool_bytes=ram_slots * slab_bytes,
        ring_capacity=128,
        completion_slots=512,
        use_device_completions=True,
    )
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init(
                state[0], state[1], state[2], layer_weights, priority_order,
                *state[3:], status_out, L, E, slab_bytes, L * E, L * E, s_active, s_active,
            )
        compute_stream.synchronize()
        assert status_out.item() == 0
        meta = state[2].cpu().tolist()
        assert meta[6] == s_active
        # Joint knapsack allocation: layer 0 (2x weight) gets 2x both persistent VRAM and exclusive RAM.
        assert (meta[17], meta[21]) == (32, 16)
        assert (meta[19], meta[23]) == (16, 8)
        # Priority order preserved in initial timestamps (hottest expert 0 > coldest expert vcap-1).
        vram_lu = state[14].cpu().tolist()
        ram_lu = state[19].cpu().tolist()
        # Clean-ring init: layer 0 reserves 4 free slots (v_warm=28 -> [0..27]), RAM=[28..43], disk=[44..63].
        # Preloaded knapsack timestamps use 2 + (v_warm - i) so the coldest preloaded slot stays above lu <= 1.
        assert vram_lu[0] == 30 and vram_lu[27] == 3 and vram_lu[28] == 0
        assert ram_lu[0] == 16 and ram_lu[15] == 1
        assert all(s >= 0 for s in state[3][:28].cpu().tolist())
        assert all(s == -1 for s in state[3][28:E].cpu().tolist())
        assert all(s == -1 for s in state[4][:28].cpu().tolist())
        assert all(s >= 0 for s in state[4][28:44].cpu().tolist())

        def run_step(layer: int, route_ids_list: list[list[int]]):
            r_ids = torch.tensor(route_ids_list, dtype=torch.int32, device=device)
            r_wts = torch.full(r_ids.shape, 0.5, dtype=torch.float32, device=device)
            out_ids = torch.full_like(r_ids, -1)
            out_wts = torch.full_like(r_wts, -1.0)
            with torch.cuda.stream(compute_stream):
                mod.tiered_moe_demand_and_remap(
                    *state, r_ids, r_wts, None, out_ids, out_wts, *active, layer, E, s_active, -1, -1,
                )
                mod.tiered_moe_wait_and_gather(
                    state[0], state[1], state[2], device_pool,
                    state[3], state[4], state[5], state[6],
                    state[9], state[10],
                    state[13], state[16], state[18], state[20],
                    *active, *staging, *layer_scales[layer],
                    layer, E, slab_bytes, b_w1, b_w2, b_w1s, b_w2s,
                )
            compute_stream.synchronize()
            u = active[0].item()
            e_ids = active[1][:u].cpu().tolist()
            _assert_gathered_matches(
                layer=layer, E=E, active_count=u, active_ids=e_ids,
                disk_slabs=disk_slabs, layer_scales=layer_scales[layer],
                staging=staging, b_w1=b_w1, b_w2=b_w2, b_w1s=b_w1s, b_w2s=b_w2s,
            )

        # 1. Exclusive 2Q admission: a cold first-touch NVMe miss (expert 50) routes through bypass
        #    VRAM and populates Host RAM (probation queue) with zero persistent VRAM eviction and
        #    zero DEV_TO_HOST traffic.
        cmds_before = len(worker.commands_seen)
        run_step(0, [[0, 50]])
        worker.wait_idle()
        new_cmds = worker.commands_seen[cmds_before:]
        assert any(op == OPCODE_DISK_TO_DEV and ext == 50 and h_off != BOUNCE_HOST_OFFSET for op, ext, h_off, _ in new_cmds)
        assert not any(op == OPCODE_DEV_TO_HOST for op, _, _, _ in new_cmds)
        assert state[3][50].item() == -1   # Not admitted to persistent VRAM on first touch
        assert state[4][50].item() >= 0    # Resident in Host RAM probation tier
        assert state[3][27].item() >= 0    # Coldest VRAM resident preserved
        assert state[3][0].item() >= 0

        # Second touch of expert 50 hits Host RAM (zero NVMe read), promotes into a clean free
        # VRAM slot via HOST_TO_DEV, and demotes coldest VRAM victim (27) to RAM via DEV_TO_HOST.
        cmds_before = len(worker.commands_seen)
        run_step(0, [[0, 50]])
        worker.wait_idle()
        new_cmds = worker.commands_seen[cmds_before:]
        assert any(op == OPCODE_HOST_TO_DEV and ext == 50 for op, ext, _, _ in new_cmds)
        assert not any(op == OPCODE_DISK_TO_DEV for op, _, _, _ in new_cmds)
        assert any(op == OPCODE_DEV_TO_HOST and ext == 27 for op, ext, _, _ in new_cmds)
        assert state[3][50].item() >= 0    # Promoted into persistent VRAM on second touch
        assert state[4][50].item() == -1   # Strictly exclusive: old RAM slot released
        assert state[3][27].item() == -1   # Coldest VRAM victim (27) evicted from VRAM

        # Demoted victim (27) must now hit Host RAM (zero NVMe read!) with bit-exact demoted weights!
        cmds_before = len(worker.commands_seen)
        run_step(0, [[0, 27]])
        worker.wait_idle()
        new_cmds = worker.commands_seen[cmds_before:]
        assert any(op == OPCODE_HOST_TO_DEV and ext == 27 for op, ext, _, _ in new_cmds)
        assert not any(op == OPCODE_DISK_TO_DEV for op, _, _, _ in new_cmds)
        assert any(op == OPCODE_DEV_TO_HOST and ext == 26 for op, ext, _, _ in new_cmds)
        assert state[3][27].item() >= 0    # Back in persistent VRAM with verified bit-exact slab!
        assert state[4][27].item() == -1   # Old RAM slot released cleanly!

        # 2. RAM hit (expert 33) promotes directly into persistent VRAM via HOST_TO_DEV + DEV_TO_HOST.
        cmds_before = len(worker.commands_seen)
        run_step(0, [[0, 33]])
        worker.wait_idle()
        new_cmds = worker.commands_seen[cmds_before:]
        assert any(op == OPCODE_HOST_TO_DEV and ext == 33 for op, ext, _, _ in new_cmds)
        assert any(op == OPCODE_DEV_TO_HOST and ext == 25 for op, ext, _, _ in new_cmds)
        assert state[3][33].item() >= 0
        assert state[4][33].item() == -1
        assert state[3][25].item() == -1

        # 3. Exclusive 2Q prefetch: RAM-resident expert 15 promotes via HOST_TO_DEV + DEV_TO_HOST,
        #    while cold disk expert 40 warms Host RAM via DISK_TO_HOST (zero NVMe demand on Layer 1).
        H = 32
        h_in = torch.ones((2, H), dtype=torch.bfloat16, device=device)
        nv = torch.tensor([2], dtype=torch.int32, device=device)
        logits_scratch = torch.zeros((2 * 8 * E,), dtype=torch.float32, device=device)
        w_router_l1 = torch.full((E, H), -1.0, dtype=torch.bfloat16, device=device)
        w_router_l1[15, :] = 10.0  # layer 1 expert 15 is in RAM (12..19)
        w_router_nv = torch.full((E, H), -1.0, dtype=torch.bfloat16, device=device)
        w_router_nv[40, :] = 10.0  # layer 1 expert 40 is on disk (20..63)
        cmds_before = len(worker.commands_seen)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_direct_prefetch(
                state[0], state[1], state[2],
                state[3], state[4],
                state[5], state[6], state[7], state[8],
                state[9], state[10], state[11],
                state[12],
                state[13], state[14], state[15], state[16], state[17],
                state[18], state[19], state[20], state[21],
                h_in, nv, logits_scratch,
                w_router_l1, None, 1, 4,
                w_router_nv, None, 1, 4,
                2, 0, 48,
            )
        compute_stream.synchronize()
        worker.wait_idle()
        pref_cmds = worker.commands_seen[cmds_before:]
        assert any(op == OPCODE_HOST_TO_DEV and ext == E + 15 for op, ext, _, _ in pref_cmds)
        assert any(op == OPCODE_DISK_TO_HOST and ext == E + 40 for op, ext, _, _ in pref_cmds)
        assert any(op == OPCODE_DEV_TO_HOST for op, _, _, _ in pref_cmds)

        # Layer 1 consumes expert 15 from VRAM (zero transfer) and promotes warmed expert 40 from RAM
        # (zero NVMe read) with exact slab data!
        cmds_before = len(worker.commands_seen)
        run_step(1, [[0, 15], [1, 40]])
        worker.wait_idle()
        step1_cmds = worker.commands_seen[cmds_before:]
        assert not any(op == OPCODE_DISK_TO_DEV for op, _, _, _ in step1_cmds)
        assert any(op == OPCODE_HOST_TO_DEV and ext == E + 40 for op, ext, _, _ in step1_cmds)
        assert state[3][E + 15].item() >= 0
        assert state[3][E + 40].item() >= 0
    finally:
        worker.stop()
        control.close()


def test_tiered_moe_cuda_high_e_warp_topk_and_2q_horizon_prefetch(kernel_mod):
    """Verify warp-parallel top-16 margin, direct clean-ring promotion, and 2-hop DISK_TO_HOST at E=896."""
    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)
    L, E, H, R = 2, 896, 32, 32
    slab_bytes = 4096
    s_active = 128
    # Persist VRAM = 2 * 400 (v_warm=392 + 8 clean_ring), exclusive RAM = 2 * 120 -> VRAM=[0..391], RAM=[392..511], disk=[512..895].
    vram_slots = s_active + 800
    ram_slots = 240

    gen = torch.Generator().manual_seed(896)
    disk_slabs = torch.randint(0, 256, (L * E, slab_bytes), dtype=torch.uint8, generator=gen)
    control, device_pool, status_out, layer_weights, priority_order, state, _active = _alloc_harness(
        device=device, L=L, E=E, slab_bytes=slab_bytes, vram_slots=vram_slots, s_active=s_active,
        ring_capacity=256, completion_slots=1024,
    )
    worker = _HostTransferWorker(
        control=control,
        device_pool=device_pool,
        device_completions=state[1],
        disk_slabs=disk_slabs,
        host_pool_bytes=ram_slots * slab_bytes,
        ring_capacity=256,
        completion_slots=1024,
        use_device_completions=True,
    )
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init(
                state[0], state[1], state[2], layer_weights, priority_order,
                *state[3:], status_out, L, E, slab_bytes, L * E, L * E, s_active, s_active,
            )
        compute_stream.synchronize()
        assert status_out.item() == 0

        # First run a tiled prefill (`tile_start >= 0`) touching 8 cold disk experts; it must route
        # through bypass and preserve all 8 clean_ring slots (`vram_owner == -1`) for decode.
        pf_ids = torch.arange(520, 528, dtype=torch.int32, device=device).view(1, 8)
        pf_wts = torch.ones((1, 8), dtype=torch.float32, device=device)
        out_loc = torch.zeros((1, 8), dtype=torch.int32, device=device)
        out_wts = torch.zeros((1, 8), dtype=torch.float32, device=device)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_demand_and_remap(
                state[0], state[1], state[2],
                state[3], state[4],
                state[5], state[6], state[7], state[8],
                state[9], state[10], state[11],
                state[12],
                state[13], state[14], state[15], state[16], state[17],
                state[18], state[19], state[20], state[21],
                pf_ids, pf_wts, None, out_loc, out_wts,
                _active[0], _active[1], _active[2], _active[3], _active[4],
                0, E, s_active, 512, 640,
            )
        compute_stream.synchronize()
        worker.wait_idle()
        assert (state[13][392:400] == -1).all(), "tiled prefill must not steal clean_ring free slots"

        # High-confidence RAM (410) promotes directly into a clean-ring persistent VRAM slot via
        # HOST_TO_DEV + full-duplex DEV_TO_HOST victim demotion; cold disk experts (700..708) warm
        # Host RAM via DISK_TO_HOST on the NVMe horizon without issuing 1-hop DISK_TO_DEV reads.
        h_in = torch.ones((8, H), dtype=torch.bfloat16, device=device)
        nv = torch.tensor([8], dtype=torch.int32, device=device)
        feat_scratch = torch.zeros((2, 8, R), dtype=torch.bfloat16, device=device)
        logits_scratch = torch.zeros((2 * 8 * E,), dtype=torch.float32, device=device)
        fc1_w = torch.zeros((R, H), dtype=torch.bfloat16, device=device)
        fc1_b = torch.zeros((R,), dtype=torch.bfloat16, device=device)
        fc2_w = torch.zeros((E, R), dtype=torch.bfloat16, device=device)
        fc2_b = torch.full((E,), -5.0, dtype=torch.bfloat16, device=device)
        for e in list(range(6)) + [410] + list(range(700, 709)):
            fc2_b[e] = 8.0
        w_router_zero = torch.zeros((E, H), dtype=torch.bfloat16, device=device)

        cmds_before = len(worker.commands_seen)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_embed_prefetch(
                state[0], state[1], state[2],
                state[3], state[4],
                state[5], state[6], state[7], state[8],
                state[9], state[10], state[11],
                state[12],
                state[13], state[14], state[15], state[16], state[17],
                state[18], state[19], state[20], state[21],
                h_in, nv, feat_scratch, logits_scratch,
                fc1_w, fc1_b, fc2_w, fc2_b,
                w_router_zero, None,
                0, 24, 24, 8, 1, 48, 1.0, 2.0, 0.0, 1, 16,
            )
        compute_stream.synchronize()
        worker.wait_idle()
        cmds = worker.commands_seen[cmds_before:]
        assert any(op == OPCODE_HOST_TO_DEV and ext == 410 for op, ext, _, _ in cmds)
        assert any(op == OPCODE_DEV_TO_HOST and ext == 391 for op, ext, _, _ in cmds)
        assert any(op == OPCODE_DISK_TO_HOST and ext == 700 for op, ext, _, _ in cmds)
        assert not any(op == OPCODE_DISK_TO_DEV for op, _, _, _ in cmds)
        assert state[5][410].item() < 800 and state[6][410].item() == 0
        assert state[9][700].item() >= 0
    finally:
        worker.stop()
        control.close()


def test_tiered_moe_cuda_fork_persists_num_valid_across_main_stream_overwrite(kernel_mod):
    """Verify _op_fork_direct_prefetch isolates transient num_valid_tokens from concurrent main-stream reuse."""
    from pathlib import Path
    from hyperflare_recipes.components.tiered_moe.ops import (
        _op_fork_direct_prefetch,
        _op_join_predict,
    )
    from hyperflare_recipes.components.tiered_moe.runtime import (
        _create_dedicated_stream,
    )
    from cuda.bindings import driver as cuda

    device = torch.device("cuda:0")
    cache_dir = str(Path(kernel_mod.__file__).resolve().parents[2])
    mod = kernel_mod
    L, E, H = 2, 64, 32
    slab_bytes = 4096
    s_active = 16
    vram_slots = s_active + 32
    ram_slots = 48  # 16 VRAM/layer ([0..11] + 4 clean ring), 24 exclusive RAM/layer ([12..35]) -> expert 20 is in RAM only
    disk_slabs = torch.randint(0, 256, (L * E, slab_bytes), dtype=torch.uint8)
    control, device_pool, status_out, layer_weights, priority_order, state, _active = _alloc_harness(
        device=device, L=L, E=E, slab_bytes=slab_bytes, vram_slots=vram_slots, s_active=s_active,
        ring_capacity=128, completion_slots=512,
    )
    worker = _HostTransferWorker(
        control=control, device_pool=device_pool, device_completions=state[1],
        disk_slabs=disk_slabs, host_pool_bytes=ram_slots * slab_bytes,
        ring_capacity=128, completion_slots=512, use_device_completions=True,
    )
    worker.start()
    aux_handle, aux_raw = _create_dedicated_stream(device)
    try:
        mod.tiered_moe_init(
            state[0], state[1], state[2], layer_weights, priority_order,
            *state[3:], status_out, L, E, slab_bytes, L * E, L * E, s_active, s_active,
        )
        torch.cuda.synchronize()
        assert status_out.item() == 0

        dir_meta = state[2]
        state_reads = [t for i, t in enumerate(state) if i != 2]
        feat_scratch = torch.zeros((1,), dtype=torch.bfloat16, device=device)
        logits_scratch = torch.zeros((2 * 8 * E,), dtype=torch.float32, device=device)
        shadow_state = torch.zeros((1,), dtype=torch.float32, device=device)
        shadow_kv = torch.zeros((1,), dtype=torch.float32, device=device)
        pred_num_valid = torch.zeros((1,), dtype=torch.int32, device=device)
        pred_reads = [logits_scratch, shadow_state, shadow_kv, pred_num_valid]

        h_in = torch.ones((1, H), dtype=torch.bfloat16, device=device)
        w_router_l1 = torch.full((E, H), -1.0, dtype=torch.bfloat16, device=device)
        w_router_l1[20, :] = 10.0  # layer 1 expert 20 is in RAM
        dummy_ids = torch.zeros((1, 4), dtype=torch.int32, device=device)
        dummy_wts = torch.ones((1, 4), dtype=torch.float32, device=device)
        transient_nv = torch.tensor([1], dtype=torch.int32, device=device)
        clobber_neg = torch.tensor([-1082130432], dtype=torch.int32, device=device)  # negative BF16 bits

        cmds_before = len(worker.commands_seen)
        _op_fork_direct_prefetch(
            dir_meta, state_reads, feat_scratch, pred_reads,
            h_in, transient_nv, dummy_ids,
            w_router_l1, None, None, None,
            1, 4, -1, 0, 1, 0, 48, aux_handle, cache_dir,
        )
        # Immediately clobber the caller's transient buffer on the main stream before joining.
        transient_nv.copy_(clobber_neg)
        _op_join_predict(dir_meta, feat_scratch, h_in, dummy_ids, dummy_wts, None, h_in, aux_handle)
        torch.cuda.synchronize()
        worker.wait_idle()

        assert pred_num_valid.item() == 1
        assert transient_nv.item() == -1082130432
        cmds = worker.commands_seen[cmds_before:]
        assert any(op == OPCODE_HOST_TO_DEV and ext == E + 20 for op, ext, _, _ in cmds)
    finally:
        with torch.cuda.device(device):
            cuda.cuStreamDestroy(aux_raw)
        worker.stop()
        control.close()


def test_tiered_moe_cuda_int8_shadow_recur_and_router_parity(kernel_mod):
    """Verify per-row INT8 packed ShadowRecur + INT8 full_router matches BF16 within quantization noise."""
    from hyperflare_recipes.components.tiered_moe_offload import quantize_rowwise_int8_packed

    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)
    L, E, H, D, R_in, E_dim, top_k = 4, 64, 128, 64, 64, 64, 4
    D_attn = 256
    slab_bytes = 4096
    s_active = 16
    vram_slots = s_active + 16 * L
    ram_slots = 16 * L

    gen = torch.Generator(device=device).manual_seed(1234)
    disk_slabs = torch.randint(0, 256, (L * E, slab_bytes), dtype=torch.uint8)
    control, device_pool, status_out, layer_weights, priority_order, state, _active = _alloc_harness(
        device=device, L=L, E=E, slab_bytes=slab_bytes, vram_slots=vram_slots, s_active=s_active,
        ring_capacity=128, completion_slots=512,
    )
    worker = _HostTransferWorker(
        control=control, device_pool=device_pool, device_completions=state[1],
        disk_slabs=disk_slabs, host_pool_bytes=ram_slots * slab_bytes,
        ring_capacity=128, completion_slots=512, use_device_completions=True,
    )
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init(
                state[0], state[1], state[2], layer_weights, priority_order,
                *state[3:], status_out, L, E, slab_bytes, L * E, L * E, s_active, s_active,
            )
        compute_stream.synchronize()
        assert status_out.item() == 0

        def rbf(shape):
            return (torch.randn(shape, device=device, generator=gen) * 0.1).to(torch.bfloat16).contiguous()

        shared_bf16 = [
            rbf((D, H)), rbf((D, E_dim)),
            rbf((D,)), rbf((D,)),
            rbf((D, 2 * D)), rbf((D,)),
            rbf((D, 2 * D)), rbf((D,)),
            rbf((D, 2 * D)), rbf((D,)),
            rbf((D,)), rbf((D_attn, D)), rbf((2 * D_attn, D)), rbf((D, D_attn)),
        ]
        for _ in range(5):
            shared_bf16.extend([rbf((D,)), rbf((D, D)), rbf((D,)), rbf((D, D)), rbf((D,)), rbf((D, D))])
        shared_i8 = [quantize_rowwise_int8_packed(t) if t.ndim == 2 else t for t in shared_bf16]

        lora_a = rbf((R_in, H)); lora_b = rbf((D, R_in)); p_in_b = rbf((D,)); e_emb = rbf((E, E_dim))
        film_g = rbf((4, D)); film_b = rbf((4, D))
        w_rd = rbf((E, H)); w_rn = rbf((E, H))
        q_dw = rbf((E, D)); q_db = rbf((E,))
        nv_fg = rbf((D,)); nv_fb = rbf((D,)); q_nw = rbf((E, D)); q_nb = rbf((E,))

        h_in = rbf((3, H))
        r_ids = torch.randint(0, E, (3, top_k), device=device, dtype=torch.int32)
        r_wts = torch.full((3, top_k), 1.0 / top_k, device=device, dtype=torch.float32)
        nv = torch.tensor([3], dtype=torch.int32, device=device)

        outs = {}
        for tag, sw, la, lb, ee, wrd, wrn, qdw, qnw in [
            ("bf16", shared_bf16, lora_a, lora_b, e_emb, w_rd, w_rn, q_dw, q_nw),
            ("int8", shared_i8, quantize_rowwise_int8_packed(lora_a), quantize_rowwise_int8_packed(lora_b),
             quantize_rowwise_int8_packed(e_emb), quantize_rowwise_int8_packed(w_rd),
             quantize_rowwise_int8_packed(w_rn), quantize_rowwise_int8_packed(q_dw),
             quantize_rowwise_int8_packed(q_nw)),
        ]:
            feat = torch.zeros((2, 8, D), dtype=torch.bfloat16, device=device)
            logits = torch.zeros((2 * 8 * E + 4 * 8 * D + 2 * 8 * 512,), dtype=torch.float32, device=device)
            s_st = torch.zeros((8, D), dtype=torch.float32, device=device)
            kv_c = torch.zeros((L, 2, 8, D_attn), dtype=torch.float32, device=device)
            for l_idx in (0, 1):
                with torch.cuda.stream(compute_stream):
                    mod.tiered_moe_predict_shadow_recur_and_issue(
                        state[0], state[1], state[2], state[3], state[4],
                        state[5], state[6], state[7], state[8],
                        state[9], state[10], state[11], state[12],
                        state[13], state[14], state[15], state[16], state[17],
                        state[18], state[19], state[20], state[21],
                        h_in, r_ids, r_wts, nv, feat, logits, s_st, kv_c,
                        sw, la, lb, p_in_b, ee, film_g, film_b,
                        wrd, None, qdw, q_db,
                        l_idx, l_idx + 1, 0,
                        nv_fg, nv_fb, wrn, None, qnw, q_nb,
                        l_idx + 2, 0,
                        3, 0, 48, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0, 0,
                    )
                compute_stream.synchronize()
            # Run one scoring pass with m_dma=1, m_nvme=1 to populate logits_dma and logits_nvme
            with torch.cuda.stream(compute_stream):
                mod.tiered_moe_predict_shadow_recur_and_issue(
                    state[0], state[1], state[2], state[3], state[4],
                    state[5], state[6], state[7], state[8],
                    state[9], state[10], state[11], state[12],
                    state[13], state[14], state[15], state[16], state[17],
                    state[18], state[19], state[20], state[21],
                    h_in, r_ids, r_wts, nv, feat, logits, s_st, kv_c,
                    sw, la, lb, p_in_b, ee, film_g, film_b,
                    wrd, None, qdw, q_db,
                    1, 2, 1,
                    nv_fg, nv_fb, wrn, None, qnw, q_nb,
                    3, 1,
                    3, 0, 48, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0, 0,
                )
            compute_stream.synchronize()
            worker.wait_idle()
            outs[tag] = (logits[: 3 * E].clone(), logits[8 * E : 8 * E + 3 * E].clone())

        cos_d = torch.nn.functional.cosine_similarity(outs["bf16"][0].flatten(), outs["int8"][0].flatten(), dim=0).item()
        cos_n = torch.nn.functional.cosine_similarity(outs["bf16"][1].flatten(), outs["int8"][1].flatten(), dim=0).item()
        assert cos_d > 0.999, f"INT8 DMA logits cosine similarity too low: {cos_d}"
        assert cos_n > 0.999, f"INT8 NVMe logits cosine similarity too low: {cos_n}"
    finally:
        worker.stop()
        control.close()


def test_tiered_moe_cuda_exclusive_ram_full_coverage_skips_nvme(kernel_mod):
    """When total_ram < L*E covers every non-VRAM expert (v_warm + rcap == E), 100% live in VRAM+RAM."""
    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)
    L, E = 2, 32
    slab_bytes = 4096
    s_active = 8
    # bypass=8, persist_vram=32 -> vcap=16/layer, clean_ring=2 -> v_warm=14, need=18/layer.
    # ram_slots=36 (< L*E=64) gives rcap=18/layer so v_warm + rcap == 32 == E (zero disk-only experts).
    vram_slots = 8 + 32
    ram_slots = 36

    disk_slabs = torch.randint(0, 256, (L * E, slab_bytes), dtype=torch.uint8)
    control, device_pool, status_out, layer_weights, priority_order, state, _active = _alloc_harness(
        device=device, L=L, E=E, slab_bytes=slab_bytes, vram_slots=vram_slots, s_active=s_active,
        ring_capacity=128, completion_slots=512,
    )
    worker = _HostTransferWorker(
        control=control, device_pool=device_pool, device_completions=state[1],
        disk_slabs=disk_slabs, host_pool_bytes=ram_slots * slab_bytes,
        ring_capacity=128, completion_slots=512, use_device_completions=True,
    )
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init(
                state[0], state[1], state[2], layer_weights, priority_order,
                *state[3:], status_out, L, E, slab_bytes, L * E, L * E, s_active, s_active,
            )
        compute_stream.synchronize()
        assert status_out.item() == 0
        meta = state[2].cpu().tolist()
        assert (meta[17], meta[21]) == (16, 16)
        assert (meta[19], meta[23]) == (18, 18)
        for l in range(L):
            v_l = state[3][l * E : (l + 1) * E].cpu().tolist()
            r_l = state[4][l * E : (l + 1) * E].cpu().tolist()
            assert all(s >= 0 for s in v_l[:14]) and all(s == -1 for s in v_l[14:])
            assert all(s == -1 for s in r_l[:14]) and all(s >= 0 for s in r_l[14:])

        # Direct prefetch with NVMe horizon enabled must skip NVMe warm completely when v_warm + rcap == E.
        logits_scratch = torch.zeros((2 * 8 * E,), dtype=torch.float32, device=device)
        h_in = torch.ones((2, 32), dtype=torch.bfloat16, device=device)
        w_router = torch.ones((E, 32), dtype=torch.bfloat16, device=device)
        cmds_before = len(worker.commands_seen)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_direct_prefetch(
                *state, h_in, None, logits_scratch,
                w_router, None, 1, 0,
                w_router, None, 1, 8,
                2, 0, 48,
            )
        compute_stream.synchronize()
        worker.wait_idle()
        assert len(worker.commands_seen) == cmds_before
    finally:
        worker.stop()
        control.close()


def test_tiered_moe_cuda_wait_only_and_direct_pool_decode_parity(kernel_mod):
    """Verify tiered_moe_wait_only + b12x::nvfp4_decode_tc_direct_pool matches dense NVFP4 decode MoE."""
    if torch.cuda.get_device_capability(0)[0] < 12:
        pytest.skip("SM120+ required")
    from b12x.moe._shared.kernels.nvfp4_decode_tc import (
        launch_nvfp4_decode_tc,
        nvfp4_decode_tc_scratch_layout,
    )

    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)
    L, E, K, inter, top_k = 1, 16, 512, 256, 4
    b_w1 = 2 * inter * (K // 2)
    b_w2 = K * (inter // 2)
    b_w1s = 2 * inter * (K // 16)
    b_w2s = K * (inter // 16)
    slab_bytes = ((b_w1 + b_w2 + b_w1s + b_w2s + 4095) // 4096) * 4096
    s_active = 16
    vram_slots = 16  # full-resident

    g = torch.Generator(device=device).manual_seed(4242)
    w1_fp4 = torch.randint(0, 256, (E, 2 * inter, K // 2), dtype=torch.uint8, device=device, generator=g)
    w2_fp4 = torch.randint(0, 256, (E, K, inter // 2), dtype=torch.uint8, device=device, generator=g)
    w1_s = torch.randint(48, 80, (E, 2 * inter, K // 16), dtype=torch.uint8, device=device, generator=g)
    w2_s = torch.randint(48, 80, (E, K, inter // 16), dtype=torch.uint8, device=device, generator=g)
    a1_g = torch.full((E,), 1.0, dtype=torch.float32, device=device)
    w1_a = torch.full((E,), 0.02, dtype=torch.float32, device=device)
    a2_g = torch.full((E,), 1.0, dtype=torch.float32, device=device)
    w2_a = torch.full((E,), 0.02, dtype=torch.float32, device=device)

    disk_slabs = torch.zeros((E, slab_bytes), dtype=torch.uint8)
    disk_slabs[:, 0:b_w1].copy_(w1_fp4.reshape(E, b_w1).cpu())
    disk_slabs[:, b_w1 : b_w1 + b_w2].copy_(w2_fp4.reshape(E, b_w2).cpu())
    disk_slabs[:, b_w1 + b_w2 : b_w1 + b_w2 + b_w1s].copy_(w1_s.reshape(E, b_w1s).cpu())
    disk_slabs[:, b_w1 + b_w2 + b_w1s : b_w1 + b_w2 + b_w1s + b_w2s].copy_(w2_s.reshape(E, b_w2s).cpu())

    control, device_pool, status_out, layer_weights, priority_order, state, active = _alloc_harness(
        device=device, L=L, E=E, slab_bytes=slab_bytes, vram_slots=vram_slots, s_active=s_active,
    )
    worker = _HostTransferWorker(
        control=control, device_pool=device_pool, device_completions=state[1],
        disk_slabs=disk_slabs, host_pool_bytes=0,
        ring_capacity=64, completion_slots=256, use_device_completions=True,
    )
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init(
                state[0], state[1], state[2], layer_weights, priority_order,
                *state[3:], status_out, L, E, slab_bytes, E, E, s_active, s_active,
            )
        compute_stream.synchronize()
        assert status_out.item() == 0

        for m in (1, 6):
            a = torch.randn((m, K), dtype=torch.bfloat16, device=device, generator=g) * 0.5
            r_ids = torch.stack([torch.randperm(E, device=device, generator=g)[:top_k] for _ in range(m)]).to(torch.int32)
            r_wts = torch.softmax(torch.randn((m, top_k), dtype=torch.float32, device=device, generator=g), dim=-1)
            local_ids = torch.empty_like(r_ids)
            local_wts = torch.empty_like(r_wts)
            _, req_bytes = nvfp4_decode_tc_scratch_layout(m, K, inter, top_k)
            scratch = torch.empty((req_bytes,), dtype=torch.uint8, device=device)
            out_dp = torch.empty((m, K), dtype=torch.bfloat16, device=device)
            out_ref = torch.empty((m, K), dtype=torch.bfloat16, device=device)

            with torch.cuda.stream(compute_stream):
                mod.tiered_moe_demand_and_remap(
                    *state, r_ids, r_wts, None, local_ids, local_wts, *active,
                    0, E, s_active, -1, -1,
                )
                mod.tiered_moe_wait_only(
                    state[0], state[1], state[2],
                    state[3], state[4], state[5], state[6],
                    state[9], state[10],
                    state[13], state[16], state[18], state[20],
                    active[0], active[1], active[3], active[4],
                    0, E,
                )
                torch.ops.b12x.nvfp4_decode_tc_direct_pool(
                    a, local_ids, local_wts, device_pool,
                    active[0], active[1], active[2],
                    a1_g, w1_a, a2_g, w2_a,
                    scratch, out_dp,
                    E, inter, slab_bytes,
                    0, b_w1, b_w1 + b_w2, b_w1 + b_w2 + b_w1s,
                    "w13", 1.0e30, False,
                )
                launch_nvfp4_decode_tc(
                    a=a, topk_ids=r_ids, topk_weights=r_wts,
                    w1_base=w1_fp4, w1s_base=w1_s, w2_base=w2_fp4, w2s_base=w2_s,
                    w1_alphas=w1_a, w2_alphas=w2_a, a1_gscale=a1_g, a2_gscale=a2_g,
                    scratch=scratch, output=out_ref, num_experts=E, inter=inter,
                    w13_layout="w13", fast_math=True,
                )
            compute_stream.synchronize()
            cos = torch.nn.functional.cosine_similarity(
                out_dp.float().flatten(), out_ref.float().flatten(), dim=0
            ).item()
            max_abs = float(out_ref.float().abs().max().item())
            max_diff = float((out_dp.float() - out_ref.float()).abs().max().item())
            assert cos > 0.99999, f"direct-pool decode parity cosine too low: {cos}"
            # BF16 atomicAdd across top_k experts can differ by up to 1-2 ULPs of the peak addend.
            assert max_diff <= max(2e-2, 0.01 * max_abs), f"max_diff={max_diff} vs max_abs={max_abs}"
    finally:
        worker.stop()
        control.close()


def test_tiered_moe_cuda_prefill_next_tile_async_prefetch(kernel_mod):
    """Prefetching tile k+1 before tile k compute turns tile k+1 misses into zero-demand hits."""
    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)
    L, E = 1, 16
    b_w1, b_w2, b_w1s, b_w2s = 1024, 1024, 512, 512
    slab_bytes = 4096
    s_active = 8
    vram_slots = 10  # bypass=8, persist_vram=2 -> experts 0,1 in VRAM; 2..15 in RAM
    ram_slots = 14   # exclusive RAM holds all 14 remaining experts [2..15]

    gen = torch.Generator().manual_seed(555)
    disk_slabs = torch.randint(0, 256, (E, slab_bytes), dtype=torch.uint8, generator=gen)
    layer_scales = tuple(torch.arange(E, dtype=torch.float32, device=device) + 10.0 * k for k in range(4))
    control, device_pool, status_out, layer_weights, priority_order, state, active = _alloc_harness(
        device=device, L=L, E=E, slab_bytes=slab_bytes, vram_slots=vram_slots, s_active=s_active,
        ring_capacity=128, completion_slots=512,
    )
    staging = [
        torch.zeros((s_active, b_w1), dtype=torch.uint8, device=device),
        torch.zeros((s_active, b_w2), dtype=torch.uint8, device=device),
        torch.zeros((s_active, b_w1s), dtype=torch.uint8, device=device),
        torch.zeros((s_active, b_w2s), dtype=torch.uint8, device=device),
        torch.zeros((s_active,), dtype=torch.float32, device=device),
        torch.zeros((s_active,), dtype=torch.float32, device=device),
        torch.zeros((s_active,), dtype=torch.float32, device=device),
        torch.zeros((s_active,), dtype=torch.float32, device=device),
    ]
    worker = _HostTransferWorker(
        control=control, device_pool=device_pool, device_completions=state[1],
        disk_slabs=disk_slabs, host_pool_bytes=ram_slots * slab_bytes,
        ring_capacity=128, completion_slots=512, use_device_completions=True,
    )
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init(
                state[0], state[1], state[2], layer_weights, priority_order,
                *state[3:], status_out, L, E, slab_bytes, E, E, s_active, s_active,
            )
        compute_stream.synchronize()
        assert status_out.item() == 0

        r_ids = torch.tensor([[e, (e + 1) % E] for e in range(E)], dtype=torch.int32, device=device)
        r_wts = torch.full_like(r_ids, 0.5, dtype=torch.float32)
        out_ids = torch.empty_like(r_ids)
        out_wts = torch.empty_like(r_wts)

        # Tile 0: [0, 8)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_demand_and_remap(*state, r_ids, r_wts, None, out_ids, out_wts, *active, 0, E, s_active, 0, 8)
            mod.tiered_moe_wait_and_gather(
                state[0], state[1], state[2], device_pool,
                state[3], state[4], state[5], state[6],
                state[9], state[10],
                state[13], state[16], state[18], state[20],
                *active, *staging, *layer_scales,
                0, E, slab_bytes, b_w1, b_w2, b_w1s, b_w2s,
            )
        compute_stream.synchronize()
        _assert_gathered_matches(
            layer=0, E=E, active_count=active[0].item(), active_ids=active[1][:active[0].item()].cpu().tolist(),
            disk_slabs=disk_slabs, layer_scales=layer_scales,
            staging=staging, b_w1=b_w1, b_w2=b_w2, b_w1s=b_w1s, b_w2s=b_w2s,
        )

        # Prefetch Tile 1 [8, 16) asynchronously right after Tile 0 wait_and_gather!
        cmds_before_pf = len(worker.commands_seen)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_prefill_prefetch_tile(
                state[0], state[1], state[2],
                state[3], state[4],
                state[5], state[6], state[7], state[8],
                state[9], state[10], state[11],
                state[13], state[14], state[15], state[16], state[17],
                state[18], state[19], state[20], state[21],
                r_ids, None, 0, E, 8, 16,
            )
        compute_stream.synchronize()
        worker.wait_idle()
        pf_cmds = worker.commands_seen[cmds_before_pf:]
        assert len(pf_cmds) == 8
        assert all(op == OPCODE_HOST_TO_DEV and 8 <= ext < 16 for op, ext, _, _ in pf_cmds)

        # Tile 1 demand_and_remap + wait_and_gather must issue ZERO new transfer commands!
        cmds_before_t1 = len(worker.commands_seen)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_demand_and_remap(*state, r_ids, r_wts, None, out_ids, out_wts, *active, 0, E, s_active, 8, 16)
            mod.tiered_moe_wait_and_gather(
                state[0], state[1], state[2], device_pool,
                state[3], state[4], state[5], state[6],
                state[9], state[10],
                state[13], state[16], state[18], state[20],
                *active, *staging, *layer_scales,
                0, E, slab_bytes, b_w1, b_w2, b_w1s, b_w2s,
            )
        compute_stream.synchronize()
        assert len(worker.commands_seen) == cmds_before_t1
        assert active[0].item() == 8
        _assert_gathered_matches(
            layer=0, E=E, active_count=8, active_ids=active[1][:8].cpu().tolist(),
            disk_slabs=disk_slabs, layer_scales=layer_scales,
            staging=staging, b_w1=b_w1, b_w2=b_w2, b_w1s=b_w1s, b_w2s=b_w2s,
        )
    finally:
        worker.stop()
        control.close()


def test_tiered_moe_cuda_demand_and_wait_single_kernel_and_m1_fast_path(kernel_mod):
    """Verify tiered_moe_demand_and_wait handles M=1 fast path (valid, masked, duplicate, n_tok=0) and inline waits."""
    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)
    L, E, slab_bytes, s_active = 1, 16, 4096, 8

    gen = torch.Generator().manual_seed(777)
    disk_slabs = torch.randint(0, 256, (E, slab_bytes), dtype=torch.uint8, generator=gen)

    # 1. Full-resident M=1 fast path (valid, duplicate, masked, and n_tok=0).
    control, device_pool, status_out, layer_weights, priority_order, state, active = _alloc_harness(
        device=device, L=L, E=E, slab_bytes=slab_bytes, vram_slots=E, s_active=s_active,
        ring_capacity=64, completion_slots=256,
    )
    worker = _HostTransferWorker(
        control=control, device_pool=device_pool, device_completions=state[1],
        disk_slabs=disk_slabs, host_pool_bytes=0,
        ring_capacity=64, completion_slots=256, use_device_completions=True,
    )
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init(
                state[0], state[1], state[2], layer_weights, priority_order,
                *state[3:], status_out, L, E, slab_bytes, E, E, s_active, s_active,
            )
        compute_stream.synchronize()
        assert status_out.item() == 0
        assert state[2][12].item() == 1
        step_before = state[2][7].item()
        cmds_before = len(worker.commands_seen)

        # Duplicate + masked route in one token: [5, 2, 5, -1].
        r_ids = torch.tensor([[5, 2, 5, -1]], dtype=torch.int32, device=device)
        r_wts = torch.tensor([[0.4, 0.3, 0.2, 0.1]], dtype=torch.float32, device=device)
        out_ids = torch.empty_like(r_ids)
        out_wts = torch.empty_like(r_wts)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_demand_and_wait(*state, r_ids, r_wts, None, out_ids, out_wts, *active, 0, E, s_active, -1, -1)
        compute_stream.synchronize()

        assert state[2][7].item() == step_before, "full_resident M=1 fast path must not mutate dir_meta[7]"
        assert len(worker.commands_seen) == cmds_before
        assert active[0].item() == 2
        assert active[1][:2].cpu().tolist() == [5, 2]
        assert out_ids[0].cpu().tolist() == [0, 1, 0, 0]
        assert out_wts[0].cpu().tolist() == pytest.approx([0.4, 0.3, 0.2, 0.0])
        assert active[2][0].item() == state[3][5].item()
        assert active[2][1].item() == state[3][2].item()

        # n_tok == 0 must zero output weights and set active_count == 0.
        nv_zero = torch.tensor([0], dtype=torch.int32, device=device)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_demand_and_wait(*state, r_ids, r_wts, nv_zero, out_ids, out_wts, *active, 0, E, s_active, -1, -1)
        compute_stream.synchronize()
        assert active[0].item() == 0
        assert out_wts[0].cpu().tolist() == [0.0, 0.0, 0.0, 0.0]
    finally:
        worker.stop()
        control.close()

    # 2. Partial-VRAM demand_and_wait must submit misses and retire them inline in one kernel.
    control2, device_pool2, status_out2, lw2, po2, state2, active2 = _alloc_harness(
        device=device, L=L, E=E, slab_bytes=slab_bytes, vram_slots=12, s_active=s_active,
        ring_capacity=64, completion_slots=256,
    )
    worker2 = _HostTransferWorker(
        control=control2, device_pool=device_pool2, device_completions=state2[1],
        disk_slabs=disk_slabs, host_pool_bytes=E * slab_bytes,
        ring_capacity=64, completion_slots=256, use_device_completions=True,
    )
    worker2.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init(
                state2[0], state2[1], state2[2], lw2, po2,
                *state2[3:], status_out2, L, E, slab_bytes, E, E, s_active, s_active,
            )
        compute_stream.synchronize()
        assert status_out2.item() == 0
        assert state2[2][12].item() == 0

        # Request cold experts [10, 11, 12, 13] via fused demand_and_wait.
        r_ids = torch.tensor([[10, 11, 12, 13]], dtype=torch.int32, device=device)
        r_wts = torch.full((1, 4), 0.25, dtype=torch.float32, device=device)
        out_ids = torch.empty_like(r_ids)
        out_wts = torch.empty_like(r_wts)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_demand_and_wait(*state2, r_ids, r_wts, None, out_ids, out_wts, *active2, 0, E, s_active, -1, -1)
        compute_stream.synchronize()

        assert active2[0].item() == 4
        for i, e in enumerate((10, 11, 12, 13)):
            slot = int(active2[2][i].item())
            assert torch.equal(device_pool2[slot].cpu(), disk_slabs[e])
            assert state2[5][e].item() == -1, "inline wait must retire inflight_slot"
    finally:
        worker2.stop()
        control2.close()


def test_tiered_moe_cuda_congestion_throttling_and_static_layer_skip(kernel_mod):
    """Verify closed-loop queue throttling at E=512 and static-residency layer skip."""
    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)
    L, E, H, R = 2, 512, 32, 32
    slab_bytes, s_active = 4096, 128
    # Layer 0 weight=0.95 -> all 512 experts resident in VRAM; Layer 1 weight=0.05 -> partial VRAM + disk.
    vram_slots = s_active + 600
    ram_slots = 0

    disk_slabs = torch.randint(0, 256, (L * E, slab_bytes), dtype=torch.uint8, generator=torch.Generator().manual_seed(512))
    control, device_pool, status_out, _, priority_order, state, _active = _alloc_harness(
        device=device, L=L, E=E, slab_bytes=slab_bytes, vram_slots=vram_slots, s_active=s_active,
        ring_capacity=256, completion_slots=1024,
    )
    layer_weights = torch.tensor([0.95, 0.05], dtype=torch.float32, device=device)
    worker = _HostTransferWorker(
        control=control, device_pool=device_pool, device_completions=state[1],
        disk_slabs=disk_slabs, host_pool_bytes=ram_slots * slab_bytes,
        ring_capacity=256, completion_slots=1024, use_device_completions=True,
    )
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init(
                state[0], state[1], state[2], layer_weights, priority_order,
                *state[3:], status_out, L, E, slab_bytes, L * E, L * E, s_active, s_active,
            )
        compute_stream.synchronize()
        assert status_out.item() == 0
        # Confirm layer 0 is 100% resident in VRAM (`vcap == E`, `rcap == 0`), layer 1 is partial.
        assert state[2][16 + 1].item() == E
        assert state[2][16 + 3].item() == 0
        assert state[2][16 + 4 + 1].item() < E

        h_in = torch.ones((1, H), dtype=torch.bfloat16, device=device)
        nv = torch.tensor([1], dtype=torch.int32, device=device)
        feat_scratch = torch.zeros((2, 8, R), dtype=torch.bfloat16, device=device)
        logits_scratch = torch.zeros((2 * 8 * E,), dtype=torch.float32, device=device)
        fc1_w = torch.zeros((R, H), dtype=torch.bfloat16, device=device)
        fc1_b = torch.zeros((R,), dtype=torch.bfloat16, device=device)
        fc2_w = torch.zeros((E, R), dtype=torch.bfloat16, device=device)
        fc2_b = torch.full((E,), -5.0, dtype=torch.bfloat16, device=device)
        # Completed bypass copies stay pinned. Give each replay fresh slots
        # and leave eight eligible experts for the final full batch.
        free_slots_per_replay = [0] + [1] * 8 + [8]
        hot_experts = range(400, 400 + sum(free_slots_per_replay))
        for e in hot_experts:
            fc2_b[e] = 8.0
        w_router_zero = torch.zeros((E, H), dtype=torch.bfloat16, device=device)

        # 1. Layer 0 is statically 100% resident -> embed_prefetch issues 0 commands.
        cmds_before = len(worker.commands_seen)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_embed_prefetch(
                *state, h_in, nv, feat_scratch, logits_scratch,
                fc1_w, fc1_b, fc2_w, fc2_b, w_router_zero, None,
                0, 16, 0, 1, 0, 48, 1.0, 2.0, 0.0, 1, len(hot_experts),
            )
        compute_stream.synchronize()
        worker.wait_idle()
        assert len(worker.commands_seen) == cmds_before

        def prefetch():
            mod.tiered_moe_embed_prefetch(
                *state, h_in, nv, feat_scratch, logits_scratch,
                fc1_w, fc1_b, fc2_w, fc2_b, w_router_zero, None,
                1, 16, 0, 1, 0, 48, 1.0, 2.0, 0.0, 1, len(hot_experts),
            )

        # Saturate the queue before the first eligible layer.
        struct.pack_into("<Q", worker.host_buf, 248, 20)
        with torch.cuda.stream(compute_stream):
            prefetch()
        compute_stream.synchronize()
        worker.wait_idle()
        assert len(worker.commands_seen) == cmds_before, "saturated NVMe queue must pause speculative prefetch"

        # A single graph must stop before the first copy, partway through a
        # batch and at its normal limit as temporary slots become available.
        struct.pack_into("<Q", worker.host_buf, 248, 0)
        base, capacity, step = state[2][5:8].tolist()
        assert capacity == s_active and step > 0
        pins = state[15][base : base + capacity]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=compute_stream):
            prefetch()

        first = 0
        for free in free_slots_per_replay:
            with torch.cuda.stream(compute_stream):
                pins.fill_(step)
                pins[first : first + free].zero_()
                graph.replay()
            compute_stream.synchronize()
            worker.wait_idle()
            copies = worker.commands_seen[cmds_before:]
            assert len(copies) == free
            assert {offset for _, _, _, offset in copies} == {
                slot * slab_bytes for slot in range(base + first, base + first + free)
            }
            for opcode, expert, _, offset in copies:
                assert opcode == OPCODE_DISK_TO_DEV
                assert expert - E in hot_experts
                slot = offset // slab_bytes
                assert state[5][expert].item() == slot
                assert torch.equal(device_pool[slot].cpu(), disk_slabs[expert])
            cmds_before += free
            first += free
    finally:
        worker.stop()
        control.close()


def test_tiered_moe_cuda_nvfp4_direct_pool_zero_staging_decode_and_prefill_parity(tmp_path, kernel_cache_dir):
    """Verify SM120 NVFP4 direct-pool decode + resident-first prefill allocate 0 B staging and match b12x across all 3 tiers."""
    device = torch.device("cuda:0")
    if torch.cuda.get_device_capability(device)[0] < 12:
        pytest.skip("SM120+ required for NVFP4 direct-pool kernels")

    from b12x.moe import fused_moe as moe
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.components.moe import PreparedRoutedExperts
    from hyperflare_recipes.components.tiered_moe_offload import (
        TieredExpertExtentPacker,
        TieredMoeConfig,
        TieredMoeRuntime,
    )

    L, E, H, I_local, top_k = 2, 24, 512, 256, 4
    torch.manual_seed(123)

    plan = moe.plan_weights(
        source=moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
        activation=moe.ActivationSpec(mode="a4", nonlinearity="silu", io_dtype=torch.bfloat16),
        geometry=moe.MoEGeometry(num_experts=E, hidden_size=H, intermediate_size=I_local),
    )

    ref_experts = []
    for _ in range(L):
        packed = moe.PackedWeights(
            w13=torch.randint(0, 256, (E, 2 * I_local, H // 2), dtype=torch.uint8, device=device),
            w2=torch.randint(0, 256, (E, H, I_local // 2), dtype=torch.uint8, device=device),
            w13_block_scales=torch.randint(36, 68, (E, 2 * I_local, H // 16), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn),
            w2_block_scales=torch.randint(36, 68, (E, H, I_local // 16), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn),
            w13_global_scales=torch.full((E,), 1.0, dtype=torch.float32, device=device),
            w2_global_scales=torch.full((E,), 1.0, dtype=torch.float32, device=device),
            input_scale=torch.full((E,), 1.0, dtype=torch.float32, device=device),
            intermediate_scale=torch.full((E,), 1.0, dtype=torch.float32, device=device),
        )
        ref_experts.append(moe.prepare_weights(plan=plan, weights=packed))

    cfg = TieredMoeConfig(
        num_layers=L, num_experts=E, hidden_size=H, intermediate_size=I_local, top_k=top_k,
        extents_dir=tmp_path / "nvfp4_dp_ext", predictor_mode="none",
        s_active_decode=8, s_active_prefill=16, max_decode_tokens=4,
    )
    packer = TieredExpertExtentPacker(cfg)
    scales = [packer.ingest_layer(l, ref_experts[l], device=device) for l in range(L)]
    routers = tuple(torch.randn((E, H), dtype=torch.bfloat16, device=device) * 0.05 for _ in range(L))
    rt = TieredMoeRuntime(
        cfg, packer, router_weights=routers, router_biases=None,
        device=device, kernel_cache=kernel_cache_dir, core_storage=None,
    )
    try:
        assert rt.direct_pool_nvfp4 is True
        assert rt.staging_tensors == []
        assert rt.staged_experts_weights is None
        assert rt.stg_w1 is None
        assert rt.prefill_wave_cap == 8

        slab_bytes = rt.layout.slab_bytes
        seg_raw = [p.read_bytes() for p in rt.seg_paths]
        dir_raw = rt.dir_path.read_bytes()
        disk_slabs = torch.empty((L * E, slab_bytes), dtype=torch.uint8)
        for idx in range(L * E):
            seg_idx, _rsv, off, nb = struct.unpack_from("<IIQQ", dir_raw, idx * 24)
            disk_slabs[idx, :nb].copy_(torch.frombuffer(bytearray(seg_raw[seg_idx][off : off + nb]), dtype=torch.uint8))

        x_dec = torch.randn((1, H), dtype=torch.bfloat16, device=device) * 0.25
        ids_dec = torch.tensor([[1, 7, 15, 23]], dtype=torch.int32, device=device)
        wts_dec = torch.tensor([[0.35, 0.25, 0.25, 0.15]], dtype=torch.float32, device=device)
        out_dec_ref = torch.empty((1, H), dtype=torch.bfloat16, device=device)
        out_dec_off = torch.empty((1, H), dtype=torch.bfloat16, device=device)

        T_pre = 36
        x_pre = torch.randn((T_pre, H), dtype=torch.bfloat16, device=device) * 0.25
        ids_pre = torch.stack(
            [torch.randperm(E, device=device)[:top_k].to(torch.int32) for _ in range(T_pre)],
            dim=0,
        )
        wts_pre = torch.softmax(torch.randn((T_pre, top_k), dtype=torch.float32, device=device), dim=-1)
        out_pre_ref = torch.empty((T_pre, H), dtype=torch.bfloat16, device=device)
        out_pre_off = torch.empty((T_pre, H), dtype=torch.bfloat16, device=device)

        with RecordedPreparationSession(
            device=device,
            checkpoint="nvfp4-direct-pool-parity",
            workload_schema="nvfp4-direct-pool",
            numerical_policy="default",
            autotune_effort="off",
        ) as session:
            arena = ScratchArena(device)
            session.register_scratch(arena)
            ref_dec = [
                PreparedRoutedExperts(
                    x_dec, ref_experts[l], ids_dec, wts_dec, out_dec_ref,
                    session=session, name=f"ref_dec_l{l}", workspace=arena,
                ).functional(session=session)
                for l in range(L)
            ]
            off_dec = [
                PreparedRoutedExperts(
                    x_dec, scales[l], ids_dec, wts_dec, out_dec_off,
                    session=session, name=f"off_dec_l{l}", workspace=arena, reserve_sms=8,
                ).functional(session=session)
                for l in range(L)
            ]
            ref_pre = [
                PreparedRoutedExperts(
                    x_pre, ref_experts[l], ids_pre, wts_pre, out_pre_ref,
                    session=session, name=f"ref_pre_l{l}", workspace=arena,
                ).functional(session=session)
                for l in range(L)
            ]
            off_pre = [
                PreparedRoutedExperts(
                    x_pre, scales[l], ids_pre, wts_pre, out_pre_off,
                    session=session, name=f"off_pre_l{l}", workspace=arena, reserve_sms=8,
                ).functional(session=session)
                for l in range(L)
            ]
            session.tune(show_progress=False)
            session.freeze()

            # Confirm zero staging buffers were allocated even after preparing decode and prefill ops.
            assert rt.staging_tensors == []
            assert rt.staged_experts_weights is None
            for l in range(L):
                assert off_dec[l]._use_direct_pool_decode is True
                assert off_dec[l].staged is None
                assert off_dec[l].plan.component_id == "moe.nvfp4_decode_tc_direct_pool"
                # Direct-pool decode is non-cooperative and carries no reserve_sms field.
                assert not hasattr(off_dec[l].plan.query, "reserve_sms")
                assert off_dec[l].workspace_nbytes == off_dec[l].plan.scratch_specs()[0].nbytes > 0
                assert off_pre[l]._use_direct_pool_prefill is True
                assert off_pre[l].staged is None
                assert off_pre[l].plan.component_id == "moe.nvfp4_prefill_direct_pool"
                assert off_pre[l].plan.query.reserve_sms == 8
                assert off_pre[l].workspace_nbytes == off_pre[l].plan.scratch_specs()[0].nbytes > 0

            compute_stream = torch.cuda.Stream(device=device)
            # Test across 3 residency regimes: 100% VRAM, partial VRAM + RAM, and 0% persistent VRAM (pure bypass).
            for regime, vram_slots, ram_slots in (
                ("full_vram", L * E, 0),
                ("partial_vram_ram", 16 + 16, 24),
                ("pure_bypass_disk", 16, 0),
            ):
                worker = _HostTransferWorker(
                    control=rt.control_region,
                    device_pool=rt.device_pool[:vram_slots],
                    device_completions=rt.device_completions,
                    disk_slabs=disk_slabs,
                    host_pool_bytes=ram_slots * slab_bytes,
                    ring_capacity=cfg.ring_capacity,
                    completion_slots=cfg.completion_slots,
                    use_device_completions=True,
                )
                worker.start()
                try:
                    with torch.cuda.stream(compute_stream):
                        rt.mod.tiered_moe_init(
                            rt.control_tensor, rt.device_completions, rt.dir_meta,
                            rt.layer_weights, rt.priority_order,
                            rt.vram_slot, rt.ram_slot,
                            rt.inflight_slot, rt.inflight_is_bypass, rt.inflight_comp, rt.inflight_cookie,
                            rt.ram_inflight_slot, rt.ram_inflight_comp, rt.ram_inflight_cookie,
                            rt.admit_score,
                            rt.vram_owner, rt.vram_last_use, rt.vram_pin_step, rt.vram_slot_comp, rt.vram_slot_cookie,
                            rt.ram_owner, rt.ram_last_use, rt.ram_slot_comp, rt.ram_slot_cookie,
                            rt.init_status,
                            L, E, slab_bytes, rt.max_vram_slots, rt.max_ram_slots, 16, 16,
                        )
                    compute_stream.synchronize()
                    assert int(rt.init_status.item()) == 0
                    cmds_after_init = len(worker.commands_seen)

                    for l in range(L):
                        with torch.cuda.stream(compute_stream):
                            y_dec_ref = ref_dec[l](x_dec, ids_dec, wts_dec)
                            y_dec_off = off_dec[l](x_dec, ids_dec, wts_dec)
                            y_pre_ref = ref_pre[l](x_pre, ids_pre, wts_pre)
                            y_pre_off = off_pre[l](x_pre, ids_pre, wts_pre)
                        compute_stream.synchronize()

                        cos_dec = torch.nn.functional.cosine_similarity(
                            y_dec_off.float().reshape(-1), y_dec_ref.float().reshape(-1), dim=0
                        ).item()
                        assert cos_dec >= 0.9995, f"{regime} L{l} decode cos={cos_dec:.6f}"

                        cos_pre = torch.nn.functional.cosine_similarity(
                            y_pre_off.float().reshape(-1), y_pre_ref.float().reshape(-1), dim=0
                        ).item()
                        assert cos_pre >= 0.9999, f"{regime} L{l} prefill cos={cos_pre:.6f}"

                        # Verify partial num_valid_tokens and zero num_valid_tokens on prefill.
                        nv_part = torch.tensor([20], dtype=torch.int32, device=device)
                        with torch.cuda.stream(compute_stream):
                            y_part_off = off_pre[l](x_pre, ids_pre, wts_pre, num_valid_tokens=nv_part)
                            y_zero_off = off_pre[l](
                                x_pre, ids_pre, wts_pre,
                                num_valid_tokens=torch.tensor([0], dtype=torch.int32, device=device),
                            )
                        compute_stream.synchronize()
                        cos_part = torch.nn.functional.cosine_similarity(
                            y_part_off[:20].float().reshape(-1), y_pre_ref[:20].float().reshape(-1), dim=0
                        ).item()
                        assert cos_part >= 0.9999, f"{regime} L{l} prefill partial cos={cos_part:.6f}"
                        assert torch.all(y_part_off[20:] == 0), f"{regime} L{l} invalid rows must be zero"
                        assert torch.all(y_zero_off == 0), f"{regime} L{l} zero valid tokens must yield zero"

                    if regime == "full_vram":
                        assert len(worker.commands_seen) == cmds_after_init, "full_vram must issue 0 transfer commands"
                    else:
                        assert len(worker.commands_seen) > cmds_after_init, f"{regime} must issue bypass transfers"
                finally:
                    worker.stop()
    finally:
        rt.close()


def test_tiered_moe_cuda_nvfp4_direct_pool_csf_resident_decode_and_prefill_parity(tmp_path, kernel_cache_dir):
    """Verify resident NVFP4 CSF scales with 2-tensor offload slabs match b12x across all 3 tiers."""
    device = torch.device("cuda:0")
    if torch.cuda.get_device_capability(device)[0] < 12:
        pytest.skip("SM120+ required for NVFP4 direct-pool CSF kernels")

    from b12x.moe import fused_moe as moe

    if not moe.nvfp4_prefill_direct_pool_supported(
        k=512, inter=256, m=16, top_k=4, csf_inline_scales=True
    ):
        pytest.skip("b12x inline CSF direct-pool kernels require flashinfer#317")
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.components.moe import PreparedRoutedExperts
    from hyperflare_recipes.components.tiered_moe_offload import (
        TieredExpertExtentPacker,
        TieredMoeConfig,
        TieredMoeRuntime,
    )

    L, E, H, I_local, top_k = 2, 24, 512, 256, 4
    torch.manual_seed(321)

    plan = moe.plan_weights(
        source=moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
        activation=moe.ActivationSpec(mode="a4", nonlinearity="silu", io_dtype=torch.bfloat16),
        geometry=moe.MoEGeometry(num_experts=E, hidden_size=H, intermediate_size=I_local),
        constraints=moe.WeightPlanConstraints(scale_compression="csf"),
    )
    scratch = (
        torch.empty((E, 2 * I_local, H // 16), dtype=torch.float8_e4m3fn, device=device),
        torch.empty((E, H, I_local // 16), dtype=torch.float8_e4m3fn, device=device),
    )

    ref_experts = []
    for layer_idx in range(L):
        # Give layers distinct scale spreads so their CSF exception tails have different lengths.
        hi = 56 if layer_idx == 0 else 112
        packed = moe.PackedWeights(
            w13=torch.randint(0, 256, (E, 2 * I_local, H // 2), dtype=torch.uint8, device=device),
            w2=torch.randint(0, 256, (E, H, I_local // 2), dtype=torch.uint8, device=device),
            w13_block_scales=torch.randint(36, hi, (E, 2 * I_local, H // 16), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn),
            w2_block_scales=torch.randint(36, hi, (E, H, I_local // 16), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn),
            w13_global_scales=torch.full((E,), 1.0, dtype=torch.float32, device=device),
            w2_global_scales=torch.full((E,), 1.0, dtype=torch.float32, device=device),
            input_scale=torch.full((E,), 1.0, dtype=torch.float32, device=device),
            intermediate_scale=torch.full((E,), 1.0, dtype=torch.float32, device=device),
        )
        ref_experts.append(moe.prepare_weights(plan=plan, weights=packed, scale_scratch=scratch))

    cfg = TieredMoeConfig(
        num_layers=L, num_experts=E, hidden_size=H, intermediate_size=I_local, top_k=top_k,
        extents_dir=tmp_path / "nvfp4_dp_csf_ext", predictor_mode="none",
        s_active_decode=8, s_active_prefill=16, max_decode_tokens=4,
    )
    # 1. Resident export attaches CSF layers -> packs 2-tensor slabs + saves w1_csf/w2_csf.
    packer_res = TieredExpertExtentPacker(cfg)
    for l in range(L):
        packer_res.attach_resident_layer(l, ref_experts[l])
    packer_res.finalize()
    assert packer_res.layout.csf_resident_scales is True
    assert packer_res.layout.b_w1s == 0 and packer_res.layout.b_w2s == 0
    inits = packer_res.build_strided_initializers()
    assert len(inits) == L and all(len(spec.fields) == 2 for spec in inits)
    assert len(packer_res.resident_zero_ranges()) == 2 * L

    # 2. Offload export reuses extents + cached CSF planes without reloading layer 1.
    packer = TieredExpertExtentPacker(cfg)
    load_calls: list[int] = []
    scales = [
        packer.load_or_ingest(l, lambda l=l: (load_calls.append(l), ref_experts[l])[1], device=device)
        for l in range(L)
    ]
    packer.finalize()
    assert load_calls == [0]
    assert scales[0].w1_csf is not None and scales[1].w1_csf is not None
    assert scales[0].w1_csf.numel() != scales[1].w1_csf.numel()
    for l in range(L):
        assert torch.equal(scales[l].w1_csf, ref_experts[l]._impl.nvfp4_csf.first.scales.storage)
        assert torch.equal(scales[l].w2_csf, ref_experts[l]._impl.nvfp4_csf.second.scales.storage)

    routers = tuple(torch.randn((E, H), dtype=torch.bfloat16, device=device) * 0.05 for _ in range(L))
    rt = TieredMoeRuntime(
        cfg, packer, router_weights=routers, router_biases=None,
        device=device, kernel_cache=kernel_cache_dir, core_storage=None,
    )
    try:
        assert rt.direct_pool_nvfp4 is True
        assert rt.staging_tensors == []
        assert rt.staged_experts_weights is None

        slab_bytes = rt.layout.slab_bytes
        seg_raw = [p.read_bytes() for p in rt.seg_paths]
        dir_raw = rt.dir_path.read_bytes()
        disk_slabs = torch.empty((L * E, slab_bytes), dtype=torch.uint8)
        for idx in range(L * E):
            seg_idx, _rsv, off, nb = struct.unpack_from("<IIQQ", dir_raw, idx * 24)
            disk_slabs[idx, :nb].copy_(torch.frombuffer(bytearray(seg_raw[seg_idx][off : off + nb]), dtype=torch.uint8))

        x_dec = torch.randn((1, H), dtype=torch.bfloat16, device=device) * 0.25
        ids_dec = torch.tensor([[1, 7, 15, 23]], dtype=torch.int32, device=device)
        wts_dec = torch.tensor([[0.35, 0.25, 0.25, 0.15]], dtype=torch.float32, device=device)
        out_dec_ref = torch.empty((1, H), dtype=torch.bfloat16, device=device)
        out_dec_off = torch.empty((1, H), dtype=torch.bfloat16, device=device)

        T_pre = 36
        x_pre = torch.randn((T_pre, H), dtype=torch.bfloat16, device=device) * 0.25
        ids_pre = torch.stack(
            [torch.randperm(E, device=device)[:top_k].to(torch.int32) for _ in range(T_pre)],
            dim=0,
        )
        wts_pre = torch.softmax(torch.randn((T_pre, top_k), dtype=torch.float32, device=device), dim=-1)
        out_pre_ref = torch.empty((T_pre, H), dtype=torch.bfloat16, device=device)
        out_pre_off = torch.empty((T_pre, H), dtype=torch.bfloat16, device=device)

        with RecordedPreparationSession(
            device=device,
            checkpoint="nvfp4-direct-pool-csf-parity",
            workload_schema="nvfp4-direct-pool-csf",
            numerical_policy="default",
            autotune_effort="off",
        ) as session:
            arena = ScratchArena(device)
            session.register_scratch(arena)
            ref_dec = [
                PreparedRoutedExperts(
                    x_dec, ref_experts[l], ids_dec, wts_dec, out_dec_ref,
                    session=session, name=f"ref_csf_dec_l{l}", workspace=arena,
                ).functional(session=session)
                for l in range(L)
            ]
            off_dec = [
                PreparedRoutedExperts(
                    x_dec, scales[l], ids_dec, wts_dec, out_dec_off,
                    session=session, name=f"off_csf_dec_l{l}", workspace=arena,
                ).functional(session=session)
                for l in range(L)
            ]
            ref_pre = [
                PreparedRoutedExperts(
                    x_pre, ref_experts[l], ids_pre, wts_pre, out_pre_ref,
                    session=session, name=f"ref_csf_pre_l{l}", workspace=arena,
                ).functional(session=session)
                for l in range(L)
            ]
            off_pre = [
                PreparedRoutedExperts(
                    x_pre, scales[l], ids_pre, wts_pre, out_pre_off,
                    session=session, name=f"off_csf_pre_l{l}", workspace=arena,
                ).functional(session=session)
                for l in range(L)
            ]
            session.tune(show_progress=False)
            session.freeze()

            assert rt.staging_tensors == []
            assert off_dec[0]._csf_w1s_view.shape == off_dec[1]._csf_w1s_view.shape
            assert off_dec[0]._csf_w2s_view.shape == off_dec[1]._csf_w2s_view.shape
            assert off_pre[0]._csf_w1s_view.shape == off_pre[1]._csf_w1s_view.shape
            assert off_pre[0]._csf_w2s_view.shape == off_pre[1]._csf_w2s_view.shape

            compute_stream = torch.cuda.Stream(device=device)
            for regime, vram_slots, ram_slots in (
                ("full_vram", L * E, 0),
                ("partial_vram_ram", 16 + 16, 24),
                ("pure_bypass_disk", 16, 0),
            ):
                worker = _HostTransferWorker(
                    control=rt.control_region,
                    device_pool=rt.device_pool[:vram_slots],
                    device_completions=rt.device_completions,
                    disk_slabs=disk_slabs,
                    host_pool_bytes=ram_slots * slab_bytes,
                    ring_capacity=cfg.ring_capacity,
                    completion_slots=cfg.completion_slots,
                    use_device_completions=True,
                )
                worker.start()
                try:
                    with torch.cuda.stream(compute_stream):
                        rt.mod.tiered_moe_init(
                            rt.control_tensor, rt.device_completions, rt.dir_meta,
                            rt.layer_weights, rt.priority_order,
                            rt.vram_slot, rt.ram_slot,
                            rt.inflight_slot, rt.inflight_is_bypass, rt.inflight_comp, rt.inflight_cookie,
                            rt.ram_inflight_slot, rt.ram_inflight_comp, rt.ram_inflight_cookie,
                            rt.admit_score,
                            rt.vram_owner, rt.vram_last_use, rt.vram_pin_step, rt.vram_slot_comp, rt.vram_slot_cookie,
                            rt.ram_owner, rt.ram_last_use, rt.ram_slot_comp, rt.ram_slot_cookie,
                            rt.init_status,
                            L, E, slab_bytes, rt.max_vram_slots, rt.max_ram_slots, 16, 16,
                        )
                    compute_stream.synchronize()
                    assert int(rt.init_status.item()) == 0
                    cmds_after_init = len(worker.commands_seen)

                    for l in range(L):
                        with torch.cuda.stream(compute_stream):
                            y_dec_ref = ref_dec[l](x_dec, ids_dec, wts_dec)
                            y_dec_off = off_dec[l](x_dec, ids_dec, wts_dec)
                            y_pre_ref = ref_pre[l](x_pre, ids_pre, wts_pre)
                            y_pre_off = off_pre[l](x_pre, ids_pre, wts_pre)
                        compute_stream.synchronize()

                        cos_dec = torch.nn.functional.cosine_similarity(
                            y_dec_off.float().reshape(-1), y_dec_ref.float().reshape(-1), dim=0
                        ).item()
                        assert cos_dec >= 0.9995, f"{regime} L{l} decode cos={cos_dec:.6f}"

                        cos_pre = torch.nn.functional.cosine_similarity(
                            y_pre_off.float().reshape(-1), y_pre_ref.float().reshape(-1), dim=0
                        ).item()
                        assert cos_pre >= 0.9999, f"{regime} L{l} prefill cos={cos_pre:.6f}"

                        nv_part = torch.tensor([20], dtype=torch.int32, device=device)
                        with torch.cuda.stream(compute_stream):
                            y_part_off = off_pre[l](x_pre, ids_pre, wts_pre, num_valid_tokens=nv_part)
                            y_zero_off = off_pre[l](
                                x_pre, ids_pre, wts_pre,
                                num_valid_tokens=torch.tensor([0], dtype=torch.int32, device=device),
                            )
                        compute_stream.synchronize()
                        cos_part = torch.nn.functional.cosine_similarity(
                            y_part_off[:20].float().reshape(-1), y_pre_ref[:20].float().reshape(-1), dim=0
                        ).item()
                        assert cos_part >= 0.9999, f"{regime} L{l} prefill partial cos={cos_part:.6f}"
                        assert torch.all(y_part_off[20:] == 0), f"{regime} L{l} invalid rows must be zero"
                        assert torch.all(y_zero_off == 0), f"{regime} L{l} zero valid tokens must yield zero"

                    if regime == "full_vram":
                        assert len(worker.commands_seen) == cmds_after_init
                        # Verify CUDA graph capture and replay with pre-validated resident CSF views.
                        for cap_fn, ref_fn, tol in (
                            (lambda: off_dec[0](x_dec, ids_dec, wts_dec), lambda: ref_dec[0](x_dec, ids_dec, wts_dec), 0.9995),
                            (lambda: off_pre[0](x_pre, ids_pre, wts_pre), lambda: ref_pre[0](x_pre, ids_pre, wts_pre), 0.9999),
                        ):
                            with torch.cuda.stream(compute_stream):
                                ref_y = ref_fn()
                                _ = cap_fn()
                            compute_stream.synchronize()
                            g = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(g, stream=compute_stream):
                                y_cap = cap_fn()
                            g.replay()
                            compute_stream.synchronize()
                            cos_cap = torch.nn.functional.cosine_similarity(
                                y_cap.float().reshape(-1), ref_y.float().reshape(-1), dim=0
                            ).item()
                            assert cos_cap >= tol, f"CUDA graph replay cos={cos_cap:.6f}"
                    else:
                        assert len(worker.commands_seen) > cmds_after_init
                finally:
                    worker.stop()
    finally:
        rt.close()


@pytest.mark.parametrize("I_local", [512, 256])
def test_tiered_moe_cuda_nvfp4_w4a16_a4_prefill_csf_resident_parity(
    I_local, tmp_path, kernel_cache_dir,
):
    """Verify resident layout=1 CSF scales + 2-tensor offload slabs for W4A16 decode and calibrated A4 prefill."""
    device = torch.device("cuda:0")
    if torch.cuda.get_device_capability(device)[0] < 12:
        pytest.skip("SM120+ required for NVFP4 W4A16 A4-prefill CSF kernels")

    from b12x.moe import fused_moe as moe
    from b12x.quantization import swizzle_block_scale
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.components.moe import PreparedRoutedExperts
    from hyperflare_recipes.components.tiered_moe_offload import (
        TieredExpertExtentPacker,
        TieredMoeConfig,
        TieredMoeRuntime,
    )

    L, E, H, top_k = 2, 24, 2048, 4
    torch.manual_seed(42)

    plan = moe.plan_weights(
        source=moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
        activation=moe.ActivationSpec(mode="a16", nonlinearity="silu", io_dtype=torch.bfloat16, a4_prefill=True),
        geometry=moe.MoEGeometry(num_experts=E, hidden_size=H, intermediate_size=I_local),
        constraints=moe.WeightPlanConstraints(scale_compression="csf"),
    )
    native_plan = moe.plan_weights(
        source=moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
        activation=moe.ActivationSpec(mode="a16", nonlinearity="silu", io_dtype=torch.bfloat16, a4_prefill=True),
        geometry=moe.MoEGeometry(num_experts=E, hidden_size=H, intermediate_size=I_local),
        constraints=moe.WeightPlanConstraints(scale_compression=None),
    )
    w1_s_rows = ((2 * I_local + 127) // 128) * 128
    w1_s_cols = ((H // 16 + 3) // 4) * 4
    w2_s_rows = ((H + 127) // 128) * 128
    w2_s_cols = ((I_local // 16 + 3) // 4) * 4
    scratch = (
        torch.empty((E, w1_s_rows, w1_s_cols), dtype=torch.float8_e4m3fn, device=device),
        torch.empty((E, w2_s_rows, w2_s_cols), dtype=torch.float8_e4m3fn, device=device),
    )

    csf_experts = []
    ref_experts = []
    for layer_idx in range(L):
        hi = 56 if layer_idx == 0 else 112
        w13_s = swizzle_block_scale(
            torch.randint(36, hi, (E, 2 * I_local, H // 16), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
        )
        w2_s = swizzle_block_scale(
            torch.randint(36, hi, (E, H, I_local // 16), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
        )
        packed = moe.PackedWeights(
            w13=torch.randint(0, 256, (E, 2 * I_local, H // 2), dtype=torch.uint8, device=device),
            w2=torch.randint(0, 256, (E, H, I_local // 2), dtype=torch.uint8, device=device),
            w13_block_scales=w13_s,
            w2_block_scales=w2_s,
            w13_global_scales=torch.full((E,), 1.0, dtype=torch.float32, device=device),
            w2_global_scales=torch.full((E,), 1.0, dtype=torch.float32, device=device),
            input_scale=torch.full((E,), 1.0, dtype=torch.float32, device=device),
            intermediate_scale=torch.full((E,), 1.0, dtype=torch.float32, device=device),
        )
        ref_experts.append(moe.prepare_weights(plan=native_plan, weights=packed))
        csf_experts.append(moe.prepare_weights(plan=plan, weights=packed, scale_scratch=scratch))

    cfg = TieredMoeConfig(
        num_layers=L, num_experts=E, hidden_size=H, intermediate_size=I_local, top_k=top_k,
        extents_dir=tmp_path / f"nvfp4_w4a16_csf_ext_{I_local}", predictor_mode="none",
        s_active_decode=8, s_active_prefill=16, max_decode_tokens=4,
    )
    packer_res = TieredExpertExtentPacker(cfg)
    for l in range(L):
        packer_res.attach_resident_layer(l, csf_experts[l])
    packer_res.finalize()
    assert packer_res.layout.csf_resident_scales is True
    assert packer_res.layout.csf_destination == 1
    assert packer_res.layout.template_a4_prefill_scales is True
    assert packer_res.layout.b_w1s == 0 and packer_res.layout.b_w2s == 0

    packer = TieredExpertExtentPacker(cfg)
    load_calls: list[int] = []
    scales = [
        packer.load_or_ingest(l, lambda l=l: (load_calls.append(l), csf_experts[l])[1], device=device)
        for l in range(L)
    ]
    packer.finalize()
    assert load_calls == [0], f"expected layer 1 to reuse cached resident CSF scales, got load_calls={load_calls}"
    assert packer.layout.csf_destination == 1

    routers = tuple(torch.randn((E, H), dtype=torch.bfloat16, device=device) * 0.05 for _ in range(L))
    rt = TieredMoeRuntime(
        cfg, packer, router_weights=routers, router_biases=None,
        device=device, kernel_cache=kernel_cache_dir, core_storage=None,
    )
    try:
        assert rt.direct_pool_nvfp4 is False
        assert rt.staged_experts_weights is not None
        assert rt.stg_csf_exp_w1s is not None and rt.stg_csf_exp_w2s is not None

        slab_bytes = rt.layout.slab_bytes
        seg_raw = [p.read_bytes() for p in rt.seg_paths]
        dir_raw = rt.dir_path.read_bytes()
        disk_slabs = torch.empty((L * E, slab_bytes), dtype=torch.uint8)
        for idx in range(L * E):
            seg_idx, _rsv, off, nb = struct.unpack_from("<IIQQ", dir_raw, idx * 24)
            disk_slabs[idx, :nb].copy_(torch.frombuffer(bytearray(seg_raw[seg_idx][off : off + nb]), dtype=torch.uint8))

        x_dec = torch.randn((4, H), dtype=torch.bfloat16, device=device) * 0.25
        ids_dec = torch.stack([torch.randperm(E, device=device)[:top_k].to(torch.int32) for _ in range(4)], dim=0)
        wts_dec = torch.softmax(torch.randn((4, top_k), dtype=torch.float32, device=device), dim=-1)
        out_dec_ref = torch.empty((4, H), dtype=torch.bfloat16, device=device)
        out_dec_off = torch.empty((4, H), dtype=torch.bfloat16, device=device)

        T_pre = 36
        x_pre = torch.randn((T_pre, H), dtype=torch.bfloat16, device=device) * 0.25
        ids_pre = torch.stack([torch.randperm(E, device=device)[:top_k].to(torch.int32) for _ in range(T_pre)], dim=0)
        wts_pre = torch.softmax(torch.randn((T_pre, top_k), dtype=torch.float32, device=device), dim=-1)
        out_pre_ref = torch.empty((T_pre, H), dtype=torch.bfloat16, device=device)
        out_pre_off = torch.empty((T_pre, H), dtype=torch.bfloat16, device=device)

        with RecordedPreparationSession(
            device=device,
            checkpoint=f"nvfp4-w4a16-csf-parity-{I_local}",
            workload_schema="nvfp4-w4a16-csf",
            numerical_policy="default",
            autotune_effort="off",
        ) as session:
            arena = ScratchArena(device)
            session.register_scratch(arena)
            ref_dec = [
                PreparedRoutedExperts(
                    x_dec, ref_experts[l], ids_dec, wts_dec, out_dec_ref,
                    session=session, name=f"ref_w4a16_csf_dec_l{l}", workspace=arena, a4_prefill=False,
                ).functional(session=session)
                for l in range(L)
            ]
            off_dec = [
                PreparedRoutedExperts(
                    x_dec, scales[l], ids_dec, wts_dec, out_dec_off,
                    session=session, name=f"off_w4a16_csf_dec_l{l}", workspace=arena, a4_prefill=False,
                ).functional(session=session)
                for l in range(L)
            ]
            ref_pre = [
                PreparedRoutedExperts(
                    x_pre, ref_experts[l], ids_pre, wts_pre, out_pre_ref,
                    session=session, name=f"ref_w4a16_csf_pre_l{l}", workspace=arena, a4_prefill=True,
                ).functional(session=session)
                for l in range(L)
            ]
            off_pre = [
                PreparedRoutedExperts(
                    x_pre, scales[l], ids_pre, wts_pre, out_pre_off,
                    session=session, name=f"off_w4a16_csf_pre_l{l}", workspace=arena, a4_prefill=True,
                ).functional(session=session)
                for l in range(L)
            ]
            session.tune(show_progress=False)
            session.freeze()

            compute_stream = torch.cuda.Stream(device=device)
            for regime, vram_slots, ram_slots in (
                ("full_vram", L * E, 0),
                ("partial_vram_ram", 16 + 16, 24),
                ("pure_bypass_disk", 16, 0),
            ):
                worker = _HostTransferWorker(
                    control=rt.control_region,
                    device_pool=rt.device_pool[:vram_slots],
                    device_completions=rt.device_completions,
                    disk_slabs=disk_slabs,
                    host_pool_bytes=ram_slots * slab_bytes,
                    ring_capacity=cfg.ring_capacity,
                    completion_slots=cfg.completion_slots,
                    use_device_completions=True,
                )
                worker.start()
                try:
                    with torch.cuda.stream(compute_stream):
                        rt.mod.tiered_moe_init(
                            rt.control_tensor, rt.device_completions, rt.dir_meta,
                            rt.layer_weights, rt.priority_order,
                            rt.vram_slot, rt.ram_slot,
                            rt.inflight_slot, rt.inflight_is_bypass, rt.inflight_comp, rt.inflight_cookie,
                            rt.ram_inflight_slot, rt.ram_inflight_comp, rt.ram_inflight_cookie,
                            rt.admit_score,
                            rt.vram_owner, rt.vram_last_use, rt.vram_pin_step, rt.vram_slot_comp, rt.vram_slot_cookie,
                            rt.ram_owner, rt.ram_last_use, rt.ram_slot_comp, rt.ram_slot_cookie,
                            rt.init_status,
                            L, E, slab_bytes, rt.max_vram_slots, rt.max_ram_slots, 16, 16,
                        )
                    compute_stream.synchronize()
                    assert int(rt.init_status.item()) == 0
                    for l in range(L):
                        with torch.cuda.stream(compute_stream):
                            y_dec_ref = ref_dec[l](x_dec, ids_dec, wts_dec).clone()
                            y_dec_off = off_dec[l](x_dec, ids_dec, wts_dec).clone()
                            y_pre_ref = ref_pre[l](x_pre, ids_pre, wts_pre).clone()
                            y_pre_off = off_pre[l](x_pre, ids_pre, wts_pre).clone()
                        compute_stream.synchronize()
                        cos_dec = torch.nn.functional.cosine_similarity(
                            y_dec_off.float().reshape(-1), y_dec_ref.float().reshape(-1), dim=0
                        ).item()
                        cos_pre = torch.nn.functional.cosine_similarity(
                            y_pre_off.float().reshape(-1), y_pre_ref.float().reshape(-1), dim=0
                        ).item()
                        assert cos_dec >= 0.9995, f"{regime} L{l} W4A16 decode cos={cos_dec:.6f}"
                        assert cos_pre >= 0.9995, f"{regime} L{l} A4 prefill cos={cos_pre:.6f}"
                finally:
                    worker.stop()
    finally:
        rt.close()


@pytest.mark.parametrize("I_local", [320, 160])
def test_tiered_moe_cuda_nvfp4_staged_csf_resident_decode_and_prefill_parity(
    I_local, tmp_path, kernel_cache_dir,
):
    """Verify staged resident-CSF offload parity for non-128-multiple intermediate sizes (TP2 I=320 and TP4 I=160)."""
    device = torch.device("cuda:0")
    if torch.cuda.get_device_capability(device)[0] < 12:
        pytest.skip("SM120+ required for NVFP4 CSF kernels")

    from b12x.moe import fused_moe as moe
    from b12x.quantization import swizzle_block_scale
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.components.moe import PreparedRoutedExperts
    from hyperflare_recipes.components.tiered_moe_offload import (
        TieredExpertExtentPacker,
        TieredMoeConfig,
        TieredMoeRuntime,
    )

    L, E, H, top_k = 2, 24, 2560, 4
    torch.manual_seed(42)

    plan = moe.plan_weights(
        source=moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
        activation=moe.ActivationSpec(mode="a4", nonlinearity="silu", io_dtype=torch.bfloat16),
        geometry=moe.MoEGeometry(num_experts=E, hidden_size=H, intermediate_size=I_local),
        constraints=moe.WeightPlanConstraints(scale_compression="csf"),
    )
    native_plan = moe.plan_weights(
        source=moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
        activation=moe.ActivationSpec(mode="a4", nonlinearity="silu", io_dtype=torch.bfloat16),
        geometry=moe.MoEGeometry(num_experts=E, hidden_size=H, intermediate_size=I_local),
        constraints=moe.WeightPlanConstraints(scale_compression=None),
    )
    w1_s_rows = ((2 * I_local + 127) // 128) * 128
    w1_s_cols = ((H // 16 + 3) // 4) * 4
    w2_s_rows = ((H + 127) // 128) * 128
    w2_s_cols = ((I_local // 16 + 3) // 4) * 4
    scratch = (
        torch.empty((E, w1_s_rows, w1_s_cols), dtype=torch.float8_e4m3fn, device=device),
        torch.empty((E, w2_s_rows, w2_s_cols), dtype=torch.float8_e4m3fn, device=device),
    )

    csf_experts = []
    ref_experts = []
    for layer_idx in range(L):
        hi = 56 if layer_idx == 0 else 112
        w13_s = swizzle_block_scale(
            torch.randint(36, hi, (E, 2 * I_local, H // 16), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
        )
        w2_s = swizzle_block_scale(
            torch.randint(36, hi, (E, H, I_local // 16), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
        )
        packed = moe.PackedWeights(
            w13=torch.randint(0, 256, (E, 2 * I_local, H // 2), dtype=torch.uint8, device=device),
            w2=torch.randint(0, 256, (E, H, I_local // 2), dtype=torch.uint8, device=device),
            w13_block_scales=w13_s,
            w2_block_scales=w2_s,
            w13_global_scales=torch.full((E,), 1.0, dtype=torch.float32, device=device),
            w2_global_scales=torch.full((E,), 1.0, dtype=torch.float32, device=device),
            input_scale=torch.full((E,), 1.0, dtype=torch.float32, device=device),
            intermediate_scale=torch.full((E,), 1.0, dtype=torch.float32, device=device),
        )
        ref_experts.append(moe.prepare_weights(plan=native_plan, weights=packed))
        csf_experts.append(moe.prepare_weights(plan=plan, weights=packed, scale_scratch=scratch))

    cfg = TieredMoeConfig(
        num_layers=L, num_experts=E, hidden_size=H, intermediate_size=I_local, top_k=top_k,
        extents_dir=tmp_path / "nvfp4_staged_csf_ext", predictor_mode="none",
        s_active_decode=8, s_active_prefill=16, max_decode_tokens=4,
    )
    packer_res = TieredExpertExtentPacker(cfg)
    for l in range(L):
        packer_res.attach_resident_layer(l, csf_experts[l])
    packer_res.finalize()
    assert packer_res.layout.csf_resident_scales is True
    assert packer_res.layout.b_w1s == 0 and packer_res.layout.b_w2s == 0

    packer = TieredExpertExtentPacker(cfg)
    scales = [packer.load_or_ingest(l, lambda l=l: csf_experts[l], device=device) for l in range(L)]
    packer.finalize()

    routers = tuple(torch.randn((E, H), dtype=torch.bfloat16, device=device) * 0.05 for _ in range(L))
    rt = TieredMoeRuntime(
        cfg, packer, router_weights=routers, router_biases=None,
        device=device, kernel_cache=kernel_cache_dir, core_storage=None,
    )
    try:
        assert rt.direct_pool_nvfp4 is False
        assert rt.staged_experts_weights is not None
        assert rt.stg_csf_exp_w1s is not None and rt.stg_csf_exp_w2s is not None

        slab_bytes = rt.layout.slab_bytes
        seg_raw = [p.read_bytes() for p in rt.seg_paths]
        dir_raw = rt.dir_path.read_bytes()
        disk_slabs = torch.empty((L * E, slab_bytes), dtype=torch.uint8)
        for idx in range(L * E):
            seg_idx, _rsv, off, nb = struct.unpack_from("<IIQQ", dir_raw, idx * 24)
            disk_slabs[idx, :nb].copy_(torch.frombuffer(bytearray(seg_raw[seg_idx][off : off + nb]), dtype=torch.uint8))

        x_dec = torch.randn((4, H), dtype=torch.bfloat16, device=device) * 0.25
        ids_dec = torch.stack([torch.randperm(E, device=device)[:top_k].to(torch.int32) for _ in range(4)], dim=0)
        wts_dec = torch.softmax(torch.randn((4, top_k), dtype=torch.float32, device=device), dim=-1)
        out_dec_ref = torch.empty((4, H), dtype=torch.bfloat16, device=device)
        out_dec_off = torch.empty((4, H), dtype=torch.bfloat16, device=device)

        T_pre = 36
        x_pre = torch.randn((T_pre, H), dtype=torch.bfloat16, device=device) * 0.25
        ids_pre = torch.stack([torch.randperm(E, device=device)[:top_k].to(torch.int32) for _ in range(T_pre)], dim=0)
        wts_pre = torch.softmax(torch.randn((T_pre, top_k), dtype=torch.float32, device=device), dim=-1)
        out_pre_ref = torch.empty((T_pre, H), dtype=torch.bfloat16, device=device)
        out_pre_off = torch.empty((T_pre, H), dtype=torch.bfloat16, device=device)

        with RecordedPreparationSession(
            device=device,
            checkpoint="nvfp4-staged-csf-parity",
            workload_schema="nvfp4-staged-csf",
            numerical_policy="default",
            autotune_effort="off",
        ) as session:
            arena = ScratchArena(device)
            session.register_scratch(arena)
            ref_dec = [
                PreparedRoutedExperts(
                    x_dec, ref_experts[l], ids_dec, wts_dec, out_dec_ref,
                    session=session, name=f"ref_staged_csf_dec_l{l}", workspace=arena,
                ).functional(session=session)
                for l in range(L)
            ]
            off_dec = [
                PreparedRoutedExperts(
                    x_dec, scales[l], ids_dec, wts_dec, out_dec_off,
                    session=session, name=f"off_staged_csf_dec_l{l}", workspace=arena,
                ).functional(session=session)
                for l in range(L)
            ]
            ref_pre = [
                PreparedRoutedExperts(
                    x_pre, ref_experts[l], ids_pre, wts_pre, out_pre_ref,
                    session=session, name=f"ref_staged_csf_pre_l{l}", workspace=arena,
                ).functional(session=session)
                for l in range(L)
            ]
            off_pre = [
                PreparedRoutedExperts(
                    x_pre, scales[l], ids_pre, wts_pre, out_pre_off,
                    session=session, name=f"off_staged_csf_pre_l{l}", workspace=arena,
                ).functional(session=session)
                for l in range(L)
            ]
            session.tune(show_progress=False)
            session.freeze()

            compute_stream = torch.cuda.Stream(device=device)
            for regime, vram_slots, ram_slots in (
                ("full_vram", L * E, 0),
                ("partial_vram_ram", 16 + 16, 24),
                ("pure_bypass_disk", 16, 0),
            ):
                worker = _HostTransferWorker(
                    control=rt.control_region,
                    device_pool=rt.device_pool[:vram_slots],
                    device_completions=rt.device_completions,
                    disk_slabs=disk_slabs,
                    host_pool_bytes=ram_slots * slab_bytes,
                    ring_capacity=cfg.ring_capacity,
                    completion_slots=cfg.completion_slots,
                    use_device_completions=True,
                )
                worker.start()
                try:
                    with torch.cuda.stream(compute_stream):
                        rt.mod.tiered_moe_init(
                            rt.control_tensor, rt.device_completions, rt.dir_meta,
                            rt.layer_weights, rt.priority_order,
                            rt.vram_slot, rt.ram_slot,
                            rt.inflight_slot, rt.inflight_is_bypass, rt.inflight_comp, rt.inflight_cookie,
                            rt.ram_inflight_slot, rt.ram_inflight_comp, rt.ram_inflight_cookie,
                            rt.admit_score,
                            rt.vram_owner, rt.vram_last_use, rt.vram_pin_step, rt.vram_slot_comp, rt.vram_slot_cookie,
                            rt.ram_owner, rt.ram_last_use, rt.ram_slot_comp, rt.ram_slot_cookie,
                            rt.init_status,
                            L, E, slab_bytes, rt.max_vram_slots, rt.max_ram_slots, 16, 16,
                        )
                    compute_stream.synchronize()
                    assert int(rt.init_status.item()) == 0
                    for l in range(L):
                        with torch.cuda.stream(compute_stream):
                            y_dec_ref = ref_dec[l](x_dec, ids_dec, wts_dec).clone()
                            y_dec_off = off_dec[l](x_dec, ids_dec, wts_dec).clone()
                            y_pre_ref = ref_pre[l](x_pre, ids_pre, wts_pre).clone()
                            y_pre_off = off_pre[l](x_pre, ids_pre, wts_pre).clone()
                        compute_stream.synchronize()
                        cos_dec = torch.nn.functional.cosine_similarity(
                            y_dec_off.float().reshape(-1), y_dec_ref.float().reshape(-1), dim=0
                        ).item()
                        cos_pre = torch.nn.functional.cosine_similarity(
                            y_pre_off.float().reshape(-1), y_pre_ref.float().reshape(-1), dim=0
                        ).item()
                        assert cos_dec >= 0.9995, f"{regime} L{l} decode cos={cos_dec:.6f}"
                        assert cos_pre >= 0.9995, f"{regime} L{l} prefill cos={cos_pre:.6f}"

                        nv_part = torch.tensor([20], dtype=torch.int32, device=device)
                        with torch.cuda.stream(compute_stream):
                            y_part_off = off_pre[l](x_pre, ids_pre, wts_pre, num_valid_tokens=nv_part).clone()
                            y_zero_off = off_pre[l](
                                x_pre, ids_pre, wts_pre,
                                num_valid_tokens=torch.tensor([0], dtype=torch.int32, device=device),
                            ).clone()
                        compute_stream.synchronize()
                        cos_part = torch.nn.functional.cosine_similarity(
                            y_part_off[:20].float().reshape(-1), y_pre_ref[:20].float().reshape(-1), dim=0
                        ).item()
                        assert cos_part >= 0.9995, f"{regime} L{l} prefill partial cos={cos_part:.6f}"
                        assert torch.all(y_part_off[20:] == 0), f"{regime} L{l} invalid rows must be zero"
                        assert torch.all(y_zero_off == 0), f"{regime} L{l} zero valid tokens must yield zero"

                    if regime == "full_vram":
                        # Verify inactive stale active_expert_ids slots are cleared to -1 and not decoded.
                        tok0_experts = set(ids_dec[0].tolist())
                        stale_e = next(e for e in range(E) if e not in tok0_experts)
                        rt.active_expert_ids.fill_(stale_e)
                        rt.stg_csf_exp_w1s[stale_e].fill_(0xAB)
                        rt.stg_csf_exp_w2s[stale_e].fill_(0xAB)
                        nv_one = torch.tensor([1], dtype=torch.int32, device=device)
                        with torch.cuda.stream(compute_stream):
                            y_one_off = off_dec[0](x_dec, ids_dec, wts_dec, num_valid_tokens=nv_one).clone()
                            y_one_ref = ref_dec[0](x_dec, ids_dec, wts_dec).clone()
                        compute_stream.synchronize()
                        u_one = int(rt.active_count.item())
                        assert 1 <= u_one <= top_k < cfg.s_active_decode
                        assert torch.all(rt.active_expert_ids[u_one : cfg.s_active_decode] == -1)
                        assert torch.all(rt.stg_csf_exp_w1s[stale_e] == 0xAB)
                        assert torch.all(rt.stg_csf_exp_w2s[stale_e] == 0xAB)
                        cos_one = torch.nn.functional.cosine_similarity(
                            y_one_off[:1].float().reshape(-1), y_one_ref[:1].float().reshape(-1), dim=0
                        ).item()
                        assert cos_one >= 0.9995, f"partial decode cos={cos_one:.6f}"
                        assert torch.all(y_one_off[1:] == 0)

                        # Verify failed-transfer slots (gather_src_slots[u] < 0) zero staged CSF scales
                        # without decoding the failed expert or touching inactive slots >= U.
                        rt.active_count.fill_(2)
                        rt.active_expert_ids.fill_(-1)
                        rt.active_expert_ids[0] = 0
                        rt.active_expert_ids[1] = 1
                        rt.gather_src_slots.fill_(-1)
                        rt.gather_src_slots[0] = 0
                        rt.gather_src_slots[1] = -1
                        rt.staging_tensors[2].fill_(0xCD)
                        rt.staging_tensors[3].fill_(0xCD)
                        rt.stg_csf_exp_w1s[1].fill_(0xEF)
                        rt.stg_csf_exp_w2s[1].fill_(0xEF)
                        with torch.cuda.stream(compute_stream):
                            off_dec[0]._expand_staged_csf_scales(rt)
                        compute_stream.synchronize()
                        assert torch.equal(rt.staging_tensors[2][0], rt.stg_csf_exp_w1s[0])
                        assert torch.equal(rt.staging_tensors[3][0], rt.stg_csf_exp_w2s[0])
                        assert torch.all(rt.staging_tensors[2][1] == 0)
                        assert torch.all(rt.staging_tensors[3][1] == 0)
                        assert torch.all(rt.stg_csf_exp_w1s[1] == 0xEF)
                        assert torch.all(rt.stg_csf_exp_w2s[1] == 0xEF)
                        assert torch.all(rt.staging_tensors[2][2 : cfg.s_active_decode] == 0xCD)
                        assert torch.all(rt.staging_tensors[3][2 : cfg.s_active_decode] == 0xCD)

                        # Verify TorchInductor AOT compilation succeeds for staged resident-CSF decode.
                        from ignition.preparation.aot import aot_forward
                        from ignition.runtime_patches import apply as apply_runtime_patches

                        apply_runtime_patches()

                        def _compiled_staged_csf_decode():
                            return off_dec[0](x_dec, ids_dec, wts_dec)

                        compiled = aot_forward(_compiled_staged_csf_decode)
                        with torch.cuda.stream(compute_stream):
                            y_aot = compiled(_compiled_staged_csf_decode).clone()
                            y_eager = off_dec[0](x_dec, ids_dec, wts_dec).clone()
                        compute_stream.synchronize()
                        cos_aot = torch.nn.functional.cosine_similarity(
                            y_aot.float().reshape(-1), y_eager.float().reshape(-1), dim=0
                        ).item()
                        assert cos_aot >= 0.9999, f"AOT staged CSF decode cos={cos_aot:.6f}"
                finally:
                    worker.stop()
    finally:
        rt.close()


def test_tiered_moe_cuda_completion_slot_partition_and_ring_coherency(kernel_mod):
    """Verify Demand vs Background completion-slot partitioning and full ring-command coherency."""
    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)
    L, E = 2, 16
    slab_bytes = 4096
    s_active = 4
    vram_slots = s_active + 4 * L  # 4 persistent VRAM slots/layer
    ram_slots = E * L              # all experts in RAM
    comp_slots = 256               # [0, 128) PRIO_DEMAND, [128, 256) PRIO_PREFETCH/PRIO_WARM
    half = comp_slots // 2

    disk_slabs = torch.randint(0, 256, (L * E, slab_bytes), dtype=torch.uint8)
    control, device_pool, status_out, layer_weights, priority_order, state, active = _alloc_harness(
        device=device, L=L, E=E, slab_bytes=slab_bytes, vram_slots=vram_slots, s_active=s_active,
        ring_capacity=64, completion_slots=comp_slots,
    )
    worker = _HostTransferWorker(
        control=control, device_pool=device_pool, device_completions=state[1],
        disk_slabs=disk_slabs, host_pool_bytes=ram_slots * slab_bytes,
        ring_capacity=64, completion_slots=comp_slots, use_device_completions=True,
    )
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init(
                state[0], state[1], state[2], layer_weights, priority_order,
                *state[3:], status_out, L, E, slab_bytes, L * E, L * E, s_active, s_active,
            )
        compute_stream.synchronize()
        assert status_out.item() == 0

        # Interleave demand transfers (PRIO_DEMAND) and background prefetches (PRIO_PREFETCH)
        # across > 128 demand transfers so the demand partition wraps cleanly without touching [128, 256).
        logits_scratch = torch.zeros((2 * 8 * E,), dtype=torch.float32, device=device)
        h_in = torch.ones((1, 16), dtype=torch.bfloat16, device=device)
        w_router = torch.zeros((E, 16), dtype=torch.bfloat16, device=device)
        out_ids = torch.zeros((1, 2), dtype=torch.int32, device=device)
        out_wts = torch.zeros((1, 2), dtype=torch.float32, device=device)

        for step in range(80):
            e_a = 4 + (step * 2) % (E - 4)
            e_b = 4 + (step * 2 + 1) % (E - 4)
            r_ids = torch.tensor([[e_a, e_b]], dtype=torch.int32, device=device)
            r_wts = torch.tensor([[0.5, 0.5]], dtype=torch.float32, device=device)
            with torch.cuda.stream(compute_stream):
                mod.tiered_moe_demand_and_remap(
                    *state, r_ids, r_wts, None, out_ids, out_wts, *active,
                    0, E, s_active, -1, -1,
                )
                mod.tiered_moe_wait_only(
                    state[0], state[1], state[2],
                    state[3], state[4], state[5], state[6],
                    state[9], state[10],
                    state[13], state[16], state[18], state[20],
                    active[0], active[1], active[3], active[4], 0, E,
                )
            compute_stream.synchronize()
            # Trigger background prefetch on layer 1 for a cold expert
            w_router.zero_()
            w_router[4 + (step % (E - 4)), :] = 10.0
            with torch.cuda.stream(compute_stream):
                mod.tiered_moe_direct_prefetch(
                    *state, h_in, None, logits_scratch,
                    w_router, None, 1, 2,
                    w_router, None, 1, 0,
                    1, 0, 16,
                )
            compute_stream.synchronize()
            worker.wait_idle()

        demand_slots = [cs for (_, prio, cs, _, _) in worker.command_meta if prio == PRIO_DEMAND]
        bg_slots = [cs for (_, prio, cs, _, _) in worker.command_meta if prio in (PRIO_PREFETCH, PRIO_WARM)]
        assert len(demand_slots) >= 130, f"expected >= 130 demand commands, got {len(demand_slots)}"
        assert len(bg_slots) >= 8, f"expected >= 8 background commands, got {len(bg_slots)}"
        assert all(0 <= cs < half for cs in demand_slots), f"demand leaked outside [0, {half}): {demand_slots[:16]}"
        assert all(half <= cs < comp_slots for cs in bg_slots), f"bg leaked outside [{half}, {comp_slots}): {bg_slots[:16]}"
        # Verify wrap-around occurred in the demand partition and all ring metadata is coherent
        assert len(set(demand_slots)) == half
        prev_sig = 0
        for op, prio, cs, sig, res in worker.command_meta:
            assert op in (OPCODE_DISK_TO_HOST, OPCODE_HOST_TO_DEV, OPCODE_DISK_TO_DEV, OPCODE_DEV_TO_HOST)
            assert res == 0
            assert sig > prev_sig
            prev_sig = sig
    finally:
        worker.stop()
        control.close()


def _ref_rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    r = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)
    return xf * r * w.float()


def _ref_shadow_init_ctx(
    ctx_in: torch.Tensor | None,
    *,
    ctx_norm_w: torch.Tensor,
    ctx_fc1_w: torch.Tensor,
    ctx_fc1_b: torch.Tensor,
    ctx_fc2_w: torch.Tensor,
    ctx_fc2_b: torch.Tensor,
    ctx_h0_gate: torch.Tensor | None,
    ctx_h0_null: torch.Tensor | None,
    da_nw: torch.Tensor,
    da_kvw: torch.Tensor,
    ctx_mode: int,
    t_count: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Pure-PyTorch FP32 reference for tiered_moe_shadow_init_ctx."""
    if ctx_in is not None:
        xn = _ref_rms_norm(ctx_in, ctx_norm_w)
        a = torch.nn.functional.silu(xn @ ctx_fc1_w.float().T + ctx_fc1_b.float())
        s_ctx = a @ ctx_fc2_w.float().T + ctx_fc2_b.float()
        # Match shadow_depth_attn_qkv_kernel BF16 smem quantization of normalized s_x.
        x_da = _ref_rms_norm(s_ctx, da_nw).to(torch.bfloat16).float()
        d_attn = da_kvw.shape[0] // 2
        k0 = x_da @ da_kvw[:d_attn].float().T
        v0 = x_da @ da_kvw[d_attn:].float().T
        if ctx_mode == 1:
            s_state = s_ctx.clone()
        elif ctx_mode == 2:
            g = ctx_h0_gate.float() if ctx_h0_gate is not None else torch.ones_like(s_ctx[0])
            s_state = s_ctx * g[None, :]
        else:
            s_state = None
        return k0, v0, s_state
    if ctx_mode == 1 and ctx_h0_null is not None:
        return None, None, ctx_h0_null.float()[None, :].expand(t_count, -1).clone()
    return None, None, None


def _ref_shadow_recur_step(
    h_in: torch.Tensor,
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
    *,
    shared_w: list[torch.Tensor],
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    p_in_b: torch.Tensor,
    e_emb: torch.Tensor,
    film_g: torch.Tensor,
    film_b: torch.Tensor,
    w_router_dma: torch.Tensor,
    q_dma_w: torch.Tensor,
    q_dma_b: torch.Tensor,
    s_prev: torch.Tensor | None,
    kv_slots: dict[int, tuple[torch.Tensor, torch.Tensor]],
    layer: int,
    kv_slot_offset: int,
    start_slot: int,
    run_l0_gru: int,
    l0_add_ctx: int,
    inv_h_scale: float = 1.0,
    gamma_dma: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch FP32 reference for one ShadowRecurDepthAttn layer step."""
    t_cnt = h_in.shape[0]
    hf = h_in.float()
    a_in = hf @ lora_a.float().T
    e_in = (route_weights.float().unsqueeze(-1) * e_emb[route_ids.long()].float()).sum(dim=1)
    u = (
        inv_h_scale * (hf @ shared_w[0].float().T)
        + a_in @ lora_b.float().T
        + e_in @ shared_w[1].float().T
        + p_in_b.float()
    )

    do_gru = (layer > 0) or (run_l0_gru != 0)
    do_l0_add = (layer == 0) and (not do_gru) and (l0_add_ctx != 0)
    if do_gru:
        assert s_prev is not None
        # Match shadow_gru_norm_gate_kernel / shadow_gru_cand_kernel BF16 smem quantization.
        sn = _ref_rms_norm(s_prev, shared_w[2]).to(torch.bfloat16).float()
        un = _ref_rms_norm(u, shared_w[3]).to(torch.bfloat16).float()
        cat_su = torch.cat([sn, un], dim=-1)
        z = torch.sigmoid(cat_su @ shared_w[4].float().T + shared_w[5].float())
        r = torch.sigmoid(cat_su @ shared_w[6].float().T + shared_w[7].float())
        rsn = (r * sn).to(torch.bfloat16).float()
        cand = torch.nn.functional.silu(
            torch.cat([rsn, un], dim=-1) @ shared_w[8].float().T + shared_w[9].float()
        )
        s = (1.0 - z) * s_prev + z * cand
    elif do_l0_add:
        assert s_prev is not None
        s = s_prev + u
    else:
        s = u

    kv_slot = layer + kv_slot_offset
    x_da = _ref_rms_norm(s, shared_w[10]).to(torch.bfloat16).float()
    d_attn = shared_w[11].shape[0]
    q = x_da @ shared_w[11].float().T
    k = x_da @ shared_w[12][:d_attn].float().T
    v = x_da @ shared_w[12][d_attn:].float().T
    kv_slots[kv_slot] = (k, v)

    qh = q.view(t_cnt, 4, 64)
    ks = torch.stack([kv_slots[j][0].view(t_cnt, 4, 64) for j in range(start_slot, kv_slot + 1)], dim=0)
    vs = torch.stack([kv_slots[j][1].view(t_cnt, 4, 64) for j in range(start_slot, kv_slot + 1)], dim=0)
    scores = torch.einsum("thd,jthd->thj", qh, ks) * 0.125
    probs = torch.softmax(scores, dim=-1)
    attn = torch.einsum("thj,jthd->thd", probs, vs).reshape(t_cnt, d_attn)
    cur = s + attn @ shared_w[13].float().T

    for bi in range(4):
        wi = 14 + bi * 6
        xn = _ref_rms_norm(cur, shared_w[wi + 0])
        xm = xn * (1.0 + film_g[bi].float()) + film_b[bi].float()
        gate = torch.nn.functional.silu(xm @ shared_w[wi + 1].float().T + shared_w[wi + 2].float())
        up = xm @ shared_w[wi + 3].float().T + shared_w[wi + 4].float()
        cur = cur + (gate * up) @ shared_w[wi + 5].float().T

    feat_dma = cur.to(torch.bfloat16)
    logits_dma = gamma_dma * (hf @ w_router_dma.float().T) + feat_dma.float() @ q_dma_w.float().T + q_dma_b.float()
    return s, feat_dma, logits_dma


def test_tiered_moe_cuda_shadow_slot0_and_ctx_modes_parity(kernel_mod):
    """Numerical parity for tiered_moe_shadow_init_ctx + Slot-0 depth attention across v1, has_ctx=0, and ctx_modes 0/1/2."""
    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)
    L, E, H, D, R_in, E_dim, D_attn, R_ctx, T = 6, 16, 64, 32, 16, 16, 256, 32, 3
    slab_bytes = 4096
    s_active = 4
    vram_slots = 4 + L * 2
    ram_slots = L * 6

    gen_cpu = torch.Generator().manual_seed(2026)
    disk_slabs = torch.randint(0, 256, (L * E, slab_bytes), dtype=torch.uint8, generator=gen_cpu)
    control, device_pool, status_out, layer_weights, priority_order, state, _active = _alloc_harness(
        device=device, L=L, E=E, slab_bytes=slab_bytes, vram_slots=vram_slots, s_active=s_active,
        ring_capacity=128, completion_slots=512,
    )
    worker = _HostTransferWorker(
        control=control,
        device_pool=device_pool,
        device_completions=state[1],
        disk_slabs=disk_slabs,
        host_pool_bytes=ram_slots * slab_bytes,
        ring_capacity=128,
        completion_slots=512,
        use_device_completions=True,
    )
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init(
                state[0], state[1], state[2], layer_weights, priority_order,
                *state[3:], status_out, L, E, slab_bytes, L * E, L * E, s_active, s_active,
            )
        compute_stream.synchronize()
        assert status_out.item() == 0

        torch.manual_seed(1337)

        def _rand_bf16(shape, scale: float = 0.2) -> torch.Tensor:
            return (torch.randn(shape, device=device) * scale).to(torch.bfloat16).contiguous()

        shared_w = [
            _rand_bf16((D, H), 0.15),         # 0: p_in
            _rand_bf16((D, E_dim), 0.2),      # 1: e_up
            _rand_bf16((D,), 0.2) + 1.0,      # 2: gru_ns
            _rand_bf16((D,), 0.2) + 1.0,      # 3: gru_nu
            _rand_bf16((D, 2 * D), 0.15),     # 4: gru_gz_w
            _rand_bf16((D,), 0.1),            # 5: gru_gz_b
            _rand_bf16((D, 2 * D), 0.15),     # 6: gru_gr_w
            _rand_bf16((D,), 0.1),            # 7: gru_gr_b
            _rand_bf16((D, 2 * D), 0.15),     # 8: gru_gc_w
            _rand_bf16((D,), 0.1),            # 9: gru_gc_b
            _rand_bf16((D,), 0.2) + 1.0,      # 10: da_nw
            _rand_bf16((D_attn, D), 0.2),     # 11: da_qw
            _rand_bf16((2 * D_attn, D), 0.2), # 12: da_kvw
            _rand_bf16((D, D_attn), 0.15),    # 13: da_ow
        ]
        for _ in range(5):
            shared_w.extend([
                _rand_bf16((D,), 0.1) + 1.0,
                _rand_bf16((D, D), 0.15), _rand_bf16((D,), 0.1),
                _rand_bf16((D, D), 0.15), _rand_bf16((D,), 0.1),
                _rand_bf16((D, D), 0.15),
            ])
        assert len(shared_w) == 44

        layer_params = []
        for _ in range(2):
            layer_params.append(dict(
                lora_a=_rand_bf16((R_in, H), 0.15),
                lora_b=_rand_bf16((D, R_in), 0.2),
                p_in_b=_rand_bf16((D,), 0.1),
                e_emb=_rand_bf16((E, E_dim), 0.25),
                film_g=_rand_bf16((4, D), 0.2),
                film_b=_rand_bf16((4, D), 0.1),
                w_router_dma=_rand_bf16((E, H), 0.15),
                q_dma_w=_rand_bf16((E, D), 0.2),
                q_dma_b=_rand_bf16((E,), 0.1),
                h_in=_rand_bf16((T, H), 0.5),
            ))

        route_ids = torch.tensor([[0, 3], [2, 5], [1, 7]], dtype=torch.int32, device=device)
        route_weights = torch.tensor([[0.6, 0.4], [0.7, 0.3], [0.5, 0.5]], dtype=torch.float32, device=device)
        nv = torch.tensor([T], dtype=torch.int32, device=device)

        ctx_in = _rand_bf16((T, H), 0.6)
        ctx_norm_w = (_rand_bf16((H,), 0.2) + 1.0).to(torch.bfloat16)
        ctx_fc1_w = _rand_bf16((R_ctx, H), 0.15)
        ctx_fc1_b = _rand_bf16((R_ctx,), 0.1)
        ctx_fc2_w = _rand_bf16((D, R_ctx), 0.2)
        ctx_fc2_b = _rand_bf16((D,), 0.1)
        ctx_h0_gate = _rand_bf16((D,), 0.4)
        ctx_h0_null = _rand_bf16((D,), 0.3)

        def _run_cuda_2layers(
            *,
            init_ctx: bool,
            ctx_tensor: torch.Tensor | None,
            ctx_mode: int,
            h0_gate: torch.Tensor | None,
            h0_null: torch.Tensor | None,
            kv_slot_offset: int,
            start_slot: int,
            run_l0_gru: int,
            l0_add_ctx: int,
            poison_slot0: bool = False,
        ):
            feat_scratch = torch.zeros((2, 8, D), dtype=torch.bfloat16, device=device)
            logits_scratch = torch.zeros((2 * 8 * E + 4 * 8 * D + 2 * 8 * 512,), dtype=torch.float32, device=device)
            shadow_state = torch.zeros((8, D), dtype=torch.float32, device=device)
            shadow_kv_cache = torch.zeros((L + 1, 2, 8, D_attn), dtype=torch.float32, device=device)
            if poison_slot0:
                shadow_kv_cache[0, 0].fill_(1e4)
                shadow_kv_cache[0, 1].fill_(-1e4)

            if init_ctx:
                with torch.cuda.stream(compute_stream):
                    mod.tiered_moe_shadow_init_ctx(
                        state[0], state[2], ctx_tensor, nv,
                        logits_scratch, shadow_state, shadow_kv_cache,
                        ctx_norm_w, ctx_fc1_w, ctx_fc1_b, ctx_fc2_w, ctx_fc2_b,
                        h0_gate, h0_null,
                        shared_w[10], shared_w[12],
                        ctx_mode, T,
                    )
                compute_stream.synchronize()

            slot0_k = shadow_kv_cache[0, 0, :T].clone()
            slot0_v = shadow_kv_cache[0, 1, :T].clone()
            states_out, feats_out, logits_out = [], [], []
            for li in (0, 1):
                lp = layer_params[li]
                with torch.cuda.stream(compute_stream):
                    mod.tiered_moe_predict_shadow_recur_and_issue(
                        *state,
                        lp["h_in"], route_ids, route_weights, nv,
                        feat_scratch, logits_scratch, shadow_state, shadow_kv_cache,
                        shared_w,
                        lp["lora_a"], lp["lora_b"], lp["p_in_b"], lp["e_emb"],
                        lp["film_g"], lp["film_b"],
                        lp["w_router_dma"], None, lp["q_dma_w"], lp["q_dma_b"],
                        li, li + 2, 4,
                        None, None, None, None, None, None,
                        -1, 0,
                        T, 0, 48, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0, 2,
                        kv_slot_offset=kv_slot_offset,
                        start_slot=start_slot,
                        run_l0_gru=run_l0_gru if li == 0 else 0,
                        l0_add_ctx=l0_add_ctx if li == 0 else 0,
                    )
                compute_stream.synchronize()
                worker.wait_idle()
                states_out.append(shadow_state[:T].clone())
                feats_out.append(feat_scratch[0, :T, :D].clone())
                logits_out.append(logits_scratch[: T * E].view(T, E).clone())
            return slot0_k, slot0_v, states_out, feats_out, logits_out

        def _assert_matches_ref(
            *,
            init_ctx: bool,
            ctx_tensor: torch.Tensor | None,
            ctx_mode: int,
            h0_gate: torch.Tensor | None,
            h0_null: torch.Tensor | None,
            kv_slot_offset: int,
            start_slot: int,
            run_l0_gru: int,
            l0_add_ctx: int,
            poison_slot0: bool = False,
        ):
            slot0_k, slot0_v, states, feats, logits = _run_cuda_2layers(
                init_ctx=init_ctx, ctx_tensor=ctx_tensor, ctx_mode=ctx_mode,
                h0_gate=h0_gate, h0_null=h0_null,
                kv_slot_offset=kv_slot_offset, start_slot=start_slot,
                run_l0_gru=run_l0_gru, l0_add_ctx=l0_add_ctx,
                poison_slot0=poison_slot0,
            )
            kv_ref: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            s_ref = None
            if init_ctx:
                k0_ref, v0_ref, s_ref = _ref_shadow_init_ctx(
                    ctx_tensor,
                    ctx_norm_w=ctx_norm_w, ctx_fc1_w=ctx_fc1_w, ctx_fc1_b=ctx_fc1_b,
                    ctx_fc2_w=ctx_fc2_w, ctx_fc2_b=ctx_fc2_b,
                    ctx_h0_gate=h0_gate, ctx_h0_null=h0_null,
                    da_nw=shared_w[10], da_kvw=shared_w[12],
                    ctx_mode=ctx_mode, t_count=T,
                )
                if k0_ref is not None and v0_ref is not None:
                    kv_ref[0] = (k0_ref, v0_ref)
                    torch.testing.assert_close(slot0_k, k0_ref, atol=2e-3, rtol=2e-3)
                    torch.testing.assert_close(slot0_v, v0_ref, atol=2e-3, rtol=2e-3)

            for li in (0, 1):
                lp = layer_params[li]
                s_ref, feat_ref, logit_ref = _ref_shadow_recur_step(
                    lp["h_in"], route_ids, route_weights,
                    shared_w=shared_w,
                    lora_a=lp["lora_a"], lora_b=lp["lora_b"], p_in_b=lp["p_in_b"], e_emb=lp["e_emb"],
                    film_g=lp["film_g"], film_b=lp["film_b"],
                    w_router_dma=lp["w_router_dma"], q_dma_w=lp["q_dma_w"], q_dma_b=lp["q_dma_b"],
                    s_prev=s_ref, kv_slots=kv_ref,
                    layer=li, kv_slot_offset=kv_slot_offset, start_slot=start_slot,
                    run_l0_gru=run_l0_gru if li == 0 else 0,
                    l0_add_ctx=l0_add_ctx if li == 0 else 0,
                )
                torch.testing.assert_close(states[li], s_ref, atol=3e-3, rtol=3e-3)
                torch.testing.assert_close(feats[li].float(), feat_ref.float(), atol=2e-2, rtol=2e-2)
                torch.testing.assert_close(logits[li], logit_ref, atol=2e-2, rtol=2e-2)
            return states, feats, logits

        v1_states, v1_feats, v1_logits = _assert_matches_ref(
            init_ctx=False, ctx_tensor=None, ctx_mode=0, h0_gate=None, h0_null=None,
            kv_slot_offset=0, start_slot=0, run_l0_gru=0, l0_add_ctx=0,
        )
        noctx_states, noctx_feats, noctx_logits = _assert_matches_ref(
            init_ctx=False, ctx_tensor=None, ctx_mode=0, h0_gate=None, h0_null=None,
            kv_slot_offset=1, start_slot=1, run_l0_gru=0, l0_add_ctx=0, poison_slot0=True,
        )
        for li in (0, 1):
            assert torch.equal(noctx_states[li], v1_states[li])
            assert torch.equal(noctx_feats[li], v1_feats[li])
            assert torch.equal(noctx_logits[li], v1_logits[li])

        _, _, m0_logits = _assert_matches_ref(
            init_ctx=True, ctx_tensor=ctx_in, ctx_mode=0, h0_gate=None, h0_null=None,
            kv_slot_offset=1, start_slot=0, run_l0_gru=0, l0_add_ctx=0,
        )
        assert not torch.allclose(m0_logits[0], v1_logits[0], atol=1e-3)

        _assert_matches_ref(
            init_ctx=True, ctx_tensor=ctx_in, ctx_mode=1, h0_gate=None, h0_null=ctx_h0_null,
            kv_slot_offset=1, start_slot=0, run_l0_gru=1, l0_add_ctx=0,
        )
        _assert_matches_ref(
            init_ctx=True, ctx_tensor=None, ctx_mode=1, h0_gate=None, h0_null=ctx_h0_null,
            kv_slot_offset=1, start_slot=1, run_l0_gru=1, l0_add_ctx=0, poison_slot0=True,
        )
        _assert_matches_ref(
            init_ctx=True, ctx_tensor=ctx_in, ctx_mode=2, h0_gate=ctx_h0_gate, h0_null=None,
            kv_slot_offset=1, start_slot=0, run_l0_gru=0, l0_add_ctx=1,
        )
        zero_gate = torch.zeros((D,), dtype=torch.bfloat16, device=device)
        ws_states, _, _ = _assert_matches_ref(
            init_ctx=True, ctx_tensor=ctx_in, ctx_mode=2, h0_gate=zero_gate, h0_null=None,
            kv_slot_offset=1, start_slot=0, run_l0_gru=0, l0_add_ctx=1,
        )
        assert torch.equal(ws_states[0], v1_states[0])

        emb_in = _rand_bf16((T, H), 0.4)
        fc1_w = _rand_bf16((R_ctx, H), 0.15)
        fc1_ctx_w = _rand_bf16((R_ctx, H), 0.15)
        fc1_b = _rand_bf16((R_ctx,), 0.1)
        fc2_w = _rand_bf16((E, R_ctx), 0.2)
        fc2_b = _rand_bf16((E,), 0.1)
        w_router_e = _rand_bf16((E, H), 0.15)
        gamma_e, gamma_ctx = 0.8, 0.35
        feat_s = torch.zeros((2, 8, R_ctx), dtype=torch.bfloat16, device=device)
        logits_s = torch.zeros((2 * 8 * E,), dtype=torch.float32, device=device)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_embed_prefetch(
                *state,
                emb_in, nv, feat_s, logits_s,
                fc1_w, fc1_b, fc2_w, fc2_b,
                w_router_e, None,
                0, 0, 0, T, 0, 48,
                gamma_e, 0.0, 0.0, 0, 2,
                ctx_in=ctx_in, fc1_ctx_w=fc1_ctx_w, gamma_ctx=gamma_ctx,
            )
        compute_stream.synchronize()
        feat_ref = torch.nn.functional.silu(
            emb_in.float() @ fc1_w.float().T + ctx_in.float() @ fc1_ctx_w.float().T + fc1_b.float()
        ).to(torch.bfloat16)
        logits_ref = (
            gamma_e * (emb_in.float() @ w_router_e.float().T)
            + gamma_ctx * (ctx_in.float() @ w_router_e.float().T)
            + feat_ref.float() @ fc2_w.float().T
            + fc2_b.float()
        )
        torch.testing.assert_close(feat_s[0, :T, :R_ctx].float(), feat_ref.float(), atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(logits_s[: T * E].view(T, E), logits_ref, atol=2e-2, rtol=2e-2)
    finally:
        worker.stop()
        control.close()


def test_tiered_moe_cuda_ram_far_dma_and_live_tok_surv(kernel_mod):
    """Verify 100%-RAM ram_far_dma and live tok_surv large-slab unlock (including inactive lane 0)."""
    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)

    L, E, H, D = 6, 16, 32, 32
    slab_bytes, s_active = 4096, 4
    vram_slots, ram_slots = 4 + L * 2, L * E
    disk_slabs = torch.zeros((L * E, slab_bytes), dtype=torch.uint8)
    control, device_pool, status_out, layer_weights, priority_order, state, _ = _alloc_harness(
        device=device, L=L, E=E, slab_bytes=slab_bytes, vram_slots=vram_slots, s_active=s_active,
        ring_capacity=128, completion_slots=512,
    )
    worker = _HostTransferWorker(
        control=control, device_pool=device_pool, device_completions=state[1],
        disk_slabs=disk_slabs, host_pool_bytes=ram_slots * slab_bytes,
        ring_capacity=128, completion_slots=512, use_device_completions=True,
    )
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init(
                state[0], state[1], state[2], layer_weights, priority_order,
                *state[3:], status_out, L, E, slab_bytes, L * E, L * E, s_active, s_active,
            )
        compute_stream.synchronize()
        assert status_out.item() == 0

        feat_scratch = torch.zeros((2, 8, D), dtype=torch.bfloat16, device=device)
        logits_scratch = torch.zeros((2 * 8 * E + 4 * 8 * D + 2 * 8 * 512,), dtype=torch.float32, device=device)
        tok_surv = torch.zeros((8,), dtype=torch.float32, device=device)
        h_in = torch.ones((1, H), dtype=torch.bfloat16, device=device)
        nv = torch.tensor([1], dtype=torch.int32, device=device)
        w_zero = torch.zeros((E, H), dtype=torch.bfloat16, device=device)
        fc1_w = torch.zeros((D, H), dtype=torch.bfloat16, device=device)
        fc1_b = torch.zeros((D,), dtype=torch.bfloat16, device=device)
        fc2_w = torch.zeros((E, D), dtype=torch.bfloat16, device=device)
        fc2_b = torch.full((E,), -5.0, dtype=torch.bfloat16, device=device)
        fc2_b[0] = 8.0
        fc2_b[9] = 8.0

        cmds0 = len(worker.commands_seen)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_embed_prefetch(
                *state,
                h_in, nv, feat_scratch, logits_scratch,
                fc1_w, fc1_b, fc2_w, fc2_b, w_zero, None,
                2, 0, 4, 1, 0, 48, 1.0, 2.0, 2.0, 1, 2,
                tok_surv=tok_surv,
            )
        compute_stream.synchronize()
        worker.wait_idle()
        cmds = worker.commands_seen[cmds0:]
        assert any(op == OPCODE_HOST_TO_DEV and ext == 2 * E + 9 for op, ext, _, _ in cmds)
        assert not any(op == OPCODE_DISK_TO_HOST for op, _, _, _ in cmds)
    finally:
        worker.stop()
        control.close()

    # Large slab (>= 8 MiB): exercise BOTH legacy 0.52f and live tok_surv 0.60f polarities + 8-lane scan.
    L2, E2, H2, D2 = 1, 16, 32, 16
    slab_lg = 8 * 1024 * 1024
    disk_lg = torch.zeros((L2 * E2, slab_lg), dtype=torch.uint8)

    def _run_large_slab(
        surv_vals,
        *,
        active_tok: int = 5,
        f2w_val: float = 6.0,
        cal_alpha: float = 2.0,
        cal_beta: float = 2.0,
    ):
        ctrl, dpool, st_out, lw, po, st, _ = _alloc_harness(
            device=device, L=L2, E=E2, slab_bytes=slab_lg, vram_slots=4 + L2 * 2, s_active=4,
            ring_capacity=128, completion_slots=512,
        )
        wrk = _HostTransferWorker(
            control=ctrl, device_pool=dpool, device_completions=st[1],
            disk_slabs=disk_lg, host_pool_bytes=L2 * E2 * slab_lg,
            ring_capacity=128, completion_slots=512, use_device_completions=True,
        )
        wrk.start()
        try:
            with torch.cuda.stream(compute_stream):
                mod.tiered_moe_init(
                    st[0], st[1], st[2], lw, po, *st[3:], st_out, L2, E2, slab_lg, L2 * E2, L2 * E2, 4, 4,
                )
            compute_stream.synchronize()
            assert st_out.item() == 0
            ts = torch.zeros((8,), dtype=torch.float32, device=device)
            if surv_vals is not None:
                with torch.cuda.stream(compute_stream):
                    mod.tiered_moe_set_tok_surv(
                        st[2], ts, torch.tensor(surv_vals, dtype=torch.float32, device=device),
                        torch.tensor([len(surv_vals)], dtype=torch.int32, device=device),
                    )
            hx = torch.zeros((6, H2), dtype=torch.bfloat16, device=device)
            hx[active_tok, 0] = 2.0
            f1w = torch.zeros((D2, H2), dtype=torch.bfloat16, device=device)
            f1w[0, 0] = 2.0
            f2w = torch.zeros((E2, D2), dtype=torch.bfloat16, device=device)
            f2w[12, 0] = f2w_val
            f2b = torch.full((E2,), -6.0, dtype=torch.bfloat16, device=device)
            f2b[0] = 6.0
            f2b[1] = 6.0
            c0 = len(wrk.commands_seen)
            with torch.cuda.stream(compute_stream):
                mod.tiered_moe_embed_prefetch(
                    *st,
                    hx, torch.tensor([6], dtype=torch.int32, device=device),
                    torch.zeros((2, 8, D2), dtype=torch.bfloat16, device=device),
                    torch.zeros((2 * 8 * E2 + 4 * 8 * D2 + 2 * 8 * 512,), dtype=torch.float32, device=device),
                    f1w, torch.zeros((D2,), dtype=torch.bfloat16, device=device),
                    f2w, f2b, torch.zeros((E2, H2), dtype=torch.bfloat16, device=device), None,
                    0, 4, 0, 6, 0, 48, 0.0, cal_alpha, cal_beta, 1, 2,
                    tok_surv=ts,
                )
            compute_stream.synchronize()
            wrk.wait_idle()
            return [(op, ext) for op, ext, _, _ in wrk.commands_seen[c0:]]
        finally:
            wrk.stop()
            ctrl.close()

    # 1. Legacy 0.52f vs live 0.60f threshold polarity at >= 8 MiB (p_te ≈ 0.768):
    #    - t=1 (legacy surv=0.72 -> P≈0.553): >= 0.52f prefetches under legacy, < 0.60f blocked under live tok_surv!
    #    - t=3 (legacy surv=0.37 -> P≈0.284): > 0.22f small-slab gate, < 0.52f large-slab gate -> NOT prefetched!
    assert any(
        op == OPCODE_HOST_TO_DEV and ext == 12
        for op, ext in _run_large_slab(None, active_tok=1, f2w_val=3.36, cal_alpha=1.0, cal_beta=0.0)
    )
    assert not any(
        ext == 12
        for _, ext in _run_large_slab(None, active_tok=3, f2w_val=3.36, cal_alpha=1.0, cal_beta=0.0)
    )
    assert not any(
        ext == 12
        for _, ext in _run_large_slab(
            [1.0, 0.72, 0.52, 0.37, 0.27, 0.20], active_tok=1, f2w_val=3.36, cal_alpha=1.0, cal_beta=0.0
        )
    )
    assert any(
        op == OPCODE_HOST_TO_DEV and ext == 12
        for op, ext in _run_large_slab(
            [1.0, 0.90, 0.52, 0.37, 0.27, 0.20], active_tok=1, f2w_val=3.36, cal_alpha=1.0, cal_beta=0.0
        )
    )

    # 2. Live 8-lane s_has_live_surv scan at t=5 (p_te ≈ 1.0): 0.56 < 0.60 blocked, 0.85 >= 0.60 prefetched even with lane 0 == 0.
    assert not any(ext == 12 for _, ext in _run_large_slab(None))
    assert not any(ext == 12 for _, ext in _run_large_slab([1.0, 0.95, 0.92, 0.90, 0.88, 0.56]))
    assert any(op == OPCODE_HOST_TO_DEV and ext == 12 for op, ext in _run_large_slab([1.0, 0.95, 0.92, 0.90, 0.88, 0.85]))
    assert any(op == OPCODE_HOST_TO_DEV and ext == 12 for op, ext in _run_large_slab([0.0, 0.95, 0.92, 0.90, 0.88, 0.85]))
    assert not any(ext == 12 for _, ext in _run_large_slab([1.0, 0.95, 0.92, 0.90, 0.88, 0.0]))


class _VarRateHostTransferWorker:
    """Helios AsyncTransfer ABI v1 worker supporting variable-length disk extents (standalone or canonical multi-atom)."""

    def __init__(
        self,
        *,
        control: MappedHostAllocation,
        device_pool: torch.Tensor,
        device_completions: torch.Tensor,
        disk_extents: list[torch.Tensor],
        host_pool_bytes: int,
        ring_capacity: int = 128,
        completion_slots: int = 512,
        use_device_completions: bool = True,
    ) -> None:
        self.control = control
        self.host_buf = control.host_view.numpy()
        self.device_pool = device_pool
        self.device_completions = device_completions
        self.disk_extents = [ext.contiguous().cpu().pin_memory() for ext in disk_extents]
        self.host_pool = torch.zeros((max(host_pool_bytes, 4096),), dtype=torch.uint8, pin_memory=True)
        self._signal_buf = torch.zeros((1,), dtype=torch.int64, pin_memory=True)
        self.ring_capacity = ring_capacity
        self.completion_slots = completion_slots
        self.use_device_completions = use_device_completions
        self.device = device_pool.device
        self.commands_seen: list[tuple[int, int, int, int, int]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

        flags = FLAG_DEVICE_COMPLETIONS if use_device_completions else 0
        struct.pack_into(
            HEADER_FMT,
            self.host_buf,
            0,
            ABI_VERSION,
            flags,
            ring_capacity,
            completion_slots,
            len(self.disk_extents),
            4096,
            device_pool.data_ptr(),
            device_pool.numel() * device_pool.element_size(),
            host_pool_bytes,
            device_completions.data_ptr() if use_device_completions else 0,
            0,
        )
        struct.pack_into("<Q", self.host_buf, 64, 0)
        struct.pack_into("<Q", self.host_buf, 72, 1)
        struct.pack_into("<QII", self.host_buf, 128, 0, STATE_RUNNING, 0)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        struct.pack_into("<I", self.host_buf, 136, STATE_STOPPED)
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def wait_idle(self, timeout_s: float = 3.0) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            (tail,) = struct.unpack_from("<Q", self.host_buf, 64)
            (head,) = struct.unpack_from("<Q", self.host_buf, 128)
            if head >= tail:
                return
            time.sleep(0.0005)
        raise TimeoutError("varrate host worker did not drain queued commands in time")

    def _run(self) -> None:
        torch.cuda.set_device(self.device)
        copy_stream = torch.cuda.Stream(device=self.device)
        head = 0
        mask = self.ring_capacity - 1
        comp_offset = 256 + self.ring_capacity * 64
        flat_dev = self.device_pool.view(-1)

        while not self._stop.is_set():
            (tail,) = struct.unpack_from("<Q", self.host_buf, 64)
            if head == tail:
                time.sleep(0.0001)
                continue
            while head < tail:
                slot_off = 256 + (head & mask) * 64
                (
                    opcode,
                    _prio,
                    extent_id,
                    comp_slot,
                    host_off,
                    dev_off,
                    nbytes,
                    _epoch,
                    signal_value,
                    _res,
                ) = struct.unpack_from(CMD_FMT, self.host_buf, slot_off)
                self.commands_seen.append((opcode, extent_id, host_off, dev_off, nbytes))

                if opcode == OPCODE_DISK_TO_HOST:
                    self.host_pool[host_off : host_off + nbytes].copy_(self.disk_extents[extent_id][:nbytes])
                elif opcode == OPCODE_HOST_TO_DEV:
                    with torch.cuda.stream(copy_stream):
                        flat_dev[dev_off : dev_off + nbytes].copy_(
                            self.host_pool[host_off : host_off + nbytes], non_blocking=True,
                        )
                    copy_stream.synchronize()
                elif opcode == OPCODE_DISK_TO_DEV:
                    src = self.disk_extents[extent_id][:nbytes]
                    if host_off != BOUNCE_HOST_OFFSET:
                        self.host_pool[host_off : host_off + nbytes].copy_(src)
                    with torch.cuda.stream(copy_stream):
                        flat_dev[dev_off : dev_off + nbytes].copy_(src, non_blocking=True)
                    copy_stream.synchronize()
                elif opcode == OPCODE_DEV_TO_HOST:
                    with torch.cuda.stream(copy_stream):
                        self.host_pool[host_off : host_off + nbytes].copy_(
                            flat_dev[dev_off : dev_off + nbytes], non_blocking=True,
                        )
                    copy_stream.synchronize()

                if self.use_device_completions:
                    self._signal_buf[0] = signal_value
                    with torch.cuda.stream(copy_stream):
                        self.device_completions[comp_slot : comp_slot + 1].copy_(self._signal_buf, non_blocking=True)
                    copy_stream.synchronize()
                else:
                    struct.pack_into("<Q", self.host_buf, comp_offset + comp_slot * 8, signal_value)

                head += 1
                struct.pack_into("<Q", self.host_buf, 128, head)


def _alloc_varrate_harness(
    *,
    device: torch.device,
    L: int,
    E: int,
    num_rates: int,
    device_pool_bytes: int,
    s_active: int,
    ring_capacity: int = 128,
    completion_slots: int = 512,
):
    total_exp = L * E
    control_bytes = 256 + ring_capacity * 64 + completion_slots * 8
    control = MappedHostAllocation((control_bytes,), torch.uint8, device)
    control.host_view.zero_()
    device_pool = torch.zeros((device_pool_bytes,), dtype=torch.uint8, device=device)
    dev_comp = torch.zeros((completion_slots,), dtype=torch.int64, device=device)
    dir_meta = torch.zeros((16 + 4 * L * (1 + num_rates),), dtype=torch.int64, device=device)
    status_out = torch.full((1,), -1, dtype=torch.int32, device=device)
    layer_weights = torch.full((L,), 1.0 / L, dtype=torch.float32, device=device)
    priority_order = torch.arange(E, dtype=torch.int32, device=device).unsqueeze(0).expand(L, E).contiguous()

    vram_slot_byte_off = torch.zeros((total_exp,), dtype=torch.int64, device=device)
    ram_slot_byte_off = torch.zeros((total_exp,), dtype=torch.int64, device=device)

    state = [
        control.device_view,
        dev_comp,
        dir_meta,
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),   # vram_slot
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),   # ram_slot
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),   # inflight_slot
        torch.zeros((total_exp,), dtype=torch.int32, device=device),      # inflight_is_bypass
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),   # inflight_comp
        torch.zeros((total_exp,), dtype=torch.int64, device=device),      # inflight_cookie
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),   # ram_inflight_slot
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),   # ram_inflight_comp
        torch.zeros((total_exp,), dtype=torch.int64, device=device),      # ram_inflight_cookie
        torch.zeros((total_exp,), dtype=torch.int32, device=device),      # admit_score
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),   # vram_owner
        torch.zeros((total_exp,), dtype=torch.int64, device=device),      # vram_last_use
        torch.zeros((total_exp,), dtype=torch.int64, device=device),      # vram_pin_step
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),   # vram_slot_comp
        torch.zeros((total_exp,), dtype=torch.int64, device=device),      # vram_slot_cookie
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),   # ram_owner
        torch.zeros((total_exp,), dtype=torch.int64, device=device),      # ram_last_use
        torch.full((total_exp,), -1, dtype=torch.int32, device=device),   # ram_slot_comp
        torch.zeros((total_exp,), dtype=torch.int64, device=device),      # ram_slot_cookie
    ]
    canon_meta = [
        torch.zeros((total_exp,), dtype=torch.uint8, device=device),  # vram_slot_n_cmds
        torch.zeros((total_exp,), dtype=torch.uint8, device=device),  # ram_slot_n_cmds
        torch.zeros((total_exp,), dtype=torch.uint8, device=device),  # inflight_n_cmds
        torch.zeros((total_exp,), dtype=torch.uint8, device=device),  # ram_inflight_n_cmds
        torch.zeros((total_exp,), dtype=torch.uint8, device=device),  # ram_slot_format
        torch.zeros((total_exp,), dtype=torch.uint8, device=device),  # vram_slot_needs_unpack
    ]
    active = [
        torch.zeros((1,), dtype=torch.int32, device=device),
        torch.zeros((s_active,), dtype=torch.int32, device=device),
        torch.zeros((s_active,), dtype=torch.int32, device=device),
        torch.full((s_active,), -1, dtype=torch.int32, device=device),
        torch.zeros((s_active,), dtype=torch.int64, device=device),
        torch.zeros((s_active,), dtype=torch.uint8, device=device),
    ]
    return (
        control,
        device_pool,
        status_out,
        layer_weights,
        priority_order,
        vram_slot_byte_off,
        ram_slot_byte_off,
        state,
        canon_meta,
        active,
    )


def _ref_unpack_trellismx_atoms(raw: torch.Tensor, *, atoms_per_expert: int, hidden_size: int) -> torch.Tensor:
    """Bit-exact CPU reference for ``unpack_canonical_trellismx_slot_range``."""
    C = atoms_per_expert
    nbytes = int(raw.numel())
    atom_bytes = nbytes // C
    half_atom = atom_bytes // 3
    half_local = C * half_atom
    k_tiles = hidden_size // 16
    row_bytes = half_atom // k_tiles
    dst = torch.empty((nbytes,), dtype=torch.uint8)
    for c in range(C):
        a = raw[c * atom_bytes : (c + 1) * atom_bytes]
        g = a[0:half_atom]
        u = a[half_atom : 2 * half_atom]
        d = a[2 * half_atom : 3 * half_atom]
        for k in range(k_tiles):
            s0 = k * row_bytes
            d0 = (k * C + c) * row_bytes
            dst[d0 : d0 + row_bytes] = g[s0 : s0 + row_bytes]
            dst[half_local + d0 : half_local + d0 + row_bytes] = u[s0 : s0 + row_bytes]
        dst[2 * half_local + c * half_atom : 2 * half_local + (c + 1) * half_atom] = d
    return dst


def test_tiered_moe_cuda_varrate_init_demand_and_wait_bind_p8(kernel_mod):
    """End-to-end CUDA test for tiered_moe_init_varrate + direct_p8_mode + tiered_moe_wait_and_bind_p8 (+ !ok safety)."""
    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)

    L, E = 2, 8
    # Rate buckets: 12288 B (3*4096) and 24576 B (3*8192) — 4 KiB- and 12B-aligned [gate | up | down].
    rate_list = [12288, 24576]
    num_rates = len(rate_list)
    expert_rates = [0, 1, 0, 1, 0, 1, 0, 1] * L  # alternating small/large rates
    gen_cpu = torch.Generator().manual_seed(4242)
    disk_extents = [
        torch.randint(1, 255, (rate_list[r],), dtype=torch.uint8, generator=gen_cpu)
        for r in expert_rates
    ]
    total_model_bytes = sum(int(t.numel()) for t in disk_extents)
    max_slab = max(rate_list)
    s_active = 4
    # Partial VRAM: 4 bypass slots (4 * 24576) + room for ~2 persistent experts/layer (~73728 B), plus 100% RAM.
    dev_pool_bytes = 4 * max_slab + 2 * (rate_list[0] + rate_list[1])

    (
        control,
        device_pool,
        status_out,
        layer_weights,
        priority_order,
        vram_slot_byte_off,
        ram_slot_byte_off,
        state,
        canon_meta,
        active,
    ) = _alloc_varrate_harness(
        device=device,
        L=L,
        E=E,
        num_rates=num_rates,
        device_pool_bytes=dev_pool_bytes,
        s_active=s_active,
    )
    expert_rate_all = torch.tensor(expert_rates, dtype=torch.int32, device=device)
    rate_bytes_t = torch.tensor(rate_list, dtype=torch.int64, device=device)

    # 1. Non-live graph-capture warmup (dir_meta[0] == 0): wait_and_bind_p8 zeroes base tables safely.
    layer_w13_base = torch.full((2 * E,), 999, dtype=torch.int64, device=device)
    layer_w2_base = torch.full((E,), 999, dtype=torch.int64, device=device)
    with torch.cuda.stream(compute_stream):
        mod.tiered_moe_wait_and_bind_p8(
            state[0], state[1], state[2],
            state[3], state[4], state[5], state[6], state[9], state[10],
            state[13], state[16], state[18], state[20],
            active[0], active[1], active[2], active[3], active[4],
            vram_slot_byte_off, expert_rate_all, rate_bytes_t,
            layer_w13_base, layer_w2_base,
            0, E,
        )
    compute_stream.synchronize()
    assert torch.all(layer_w13_base == 0) and torch.all(layer_w2_base == 0)

    worker = _VarRateHostTransferWorker(
        control=control,
        device_pool=device_pool,
        device_completions=state[1],
        disk_extents=disk_extents,
        host_pool_bytes=total_model_bytes,
    )
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init_varrate(
                state[0], state[1], state[2],
                layer_weights, priority_order,
                expert_rate_all, rate_bytes_t,
                vram_slot_byte_off, ram_slot_byte_off,
                *state[3:],
                status_out,
                L, E, num_rates, L * E, L * E, s_active, s_active,
                *canon_meta,
            )
        compute_stream.synchronize()
        assert status_out.item() == 0

        # Verify variable-rate slot offsets are non-overlapping and every prewarmed VRAM expert matches disk bytes.
        v_slots = state[3].cpu().tolist()
        v_offs = vram_slot_byte_off.cpu().tolist()
        pool_cpu = device_pool.cpu()
        vram_hits_l0: list[int] = []
        vram_misses_l0: list[int] = []
        occupied_ranges: list[tuple[int, int]] = []
        for idx, vs in enumerate(v_slots):
            nb = rate_list[expert_rates[idx]]
            if vs >= 0:
                off = v_offs[vs]
                assert off % 4096 == 0 and off + nb <= dev_pool_bytes
                occupied_ranges.append((off, off + nb))
                assert torch.equal(pool_cpu[off : off + nb], disk_extents[idx])
                if idx < E:
                    vram_hits_l0.append(idx)
            elif idx < E:
                vram_misses_l0.append(idx)
        occupied_ranges.sort()
        for a, b in zip(occupied_ranges, occupied_ranges[1:]):
            assert a[1] <= b[0], f"overlapping VRAM byte ranges {a} vs {b}"
        assert len(vram_hits_l0) >= 2 and len(vram_misses_l0) >= 2
        # Confirm misses include both rate buckets (0 and 1).
        miss_r0 = next(e for e in vram_misses_l0 if expert_rates[e] == 0)
        miss_r1 = next(e for e in vram_misses_l0 if expert_rates[e] == 1)
        hit_r0 = next(e for e in vram_hits_l0 if expert_rates[e] == 0)
        hit_r1 = next(e for e in vram_hits_l0 if expert_rates[e] == 1)

        # 2. Demand + wait_and_bind_p8 on mixed VRAM hits & misses across both rate buckets (direct_p8_mode=1).
        route_ids = torch.tensor([[hit_r0, miss_r0], [hit_r1, miss_r1]], dtype=torch.int32, device=device)
        route_wts = torch.tensor([[0.6, 0.4], [0.7, 0.3]], dtype=torch.float32, device=device)
        out_ids = torch.full_like(route_ids, -99)
        out_wts = torch.zeros_like(route_wts)
        layer_w13_base.fill_(-1)
        layer_w2_base.fill_(-1)

        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_demand_and_remap(
                *state,
                route_ids, route_wts, None,
                out_ids, out_wts,
                active[0], active[1], active[2], active[3], active[4],
                0, E, s_active, -1, 0,
                *canon_meta, active[5],
                0, 0, 0, None,
                vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes_t, num_rates, 1,
            )
            mod.tiered_moe_wait_and_bind_p8(
                state[0], state[1], state[2],
                state[3], state[4], state[5], state[6], state[9], state[10],
                state[13], state[16], state[18], state[20],
                active[0], active[1], active[2], active[3], active[4],
                vram_slot_byte_off, expert_rate_all, rate_bytes_t,
                layer_w13_base, layer_w2_base,
                0, E,
                canon_meta[0], canon_meta[1], canon_meta[2], canon_meta[3],
                canon_meta[4], canon_meta[5], active[5],
            )
        compute_stream.synchronize()
        assert torch.equal(out_ids, route_ids)
        assert torch.equal(out_wts, route_wts)

        pool_after = device_pool.cpu()
        w13_b = layer_w13_base.cpu().tolist()
        w2_b = layer_w2_base.cpu().tolist()
        for e in (hit_r0, hit_r1, miss_r0, miss_r1):
            nb = rate_list[expert_rates[e]]
            proj_b = nb // 3
            g_off = w13_b[2 * e + 0] * 4
            u_off = w13_b[2 * e + 1] * 4
            d_off = w2_b[e] * 4
            assert u_off == g_off + proj_b and d_off == g_off + 2 * proj_b
            expected = disk_extents[e]
            assert torch.equal(pool_after[g_off : g_off + proj_b], expected[0:proj_b])
            assert torch.equal(pool_after[u_off : u_off + proj_b], expected[proj_b : 2 * proj_b])
            assert torch.equal(pool_after[d_off : d_off + proj_b], expected[2 * proj_b : 3 * proj_b])

        # 3. !ok fault-injection safety: when wait_cookie_group aborts (STATE_STOPPED), preserve existing bindings!
        worker.wait_idle()
        worker.stop()  # sets STATE_STOPPED in ControlHeader

        sentinel_g, sentinel_u, sentinel_d = 0x12345, 0x23456, 0x34567
        layer_w13_base[2 * miss_r1 + 0] = sentinel_g
        layer_w13_base[2 * miss_r1 + 1] = sentinel_u
        layer_w2_base[miss_r1] = sentinel_d
        layer_w13_base[2 * hit_r0 + 0] = -7
        layer_w13_base[2 * hit_r0 + 1] = -7
        layer_w2_base[hit_r0] = -7

        # Stage active list with one completed VRAM hit (wait_comp=-1) and one unsatisfied cookie (wait_comp=0, cookie=999999).
        active[0].fill_(2)
        active[1][0] = hit_r0
        active[1][1] = miss_r1
        active[2][0] = state[3][hit_r0]
        active[2][1] = 0
        active[3][0] = -1
        active[3][1] = 0
        active[4][0] = 0
        active[4][1] = int(state[2][9].item()) + 999999
        active[5][0] = 1
        active[5][1] = 1

        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_wait_and_bind_p8(
                state[0], state[1], state[2],
                state[3], state[4], state[5], state[6], state[9], state[10],
                state[13], state[16], state[18], state[20],
                active[0], active[1], active[2], active[3], active[4],
                vram_slot_byte_off, expert_rate_all, rate_bytes_t,
                layer_w13_base, layer_w2_base,
                0, E,
                canon_meta[0], canon_meta[1], canon_meta[2], canon_meta[3],
                canon_meta[4], canon_meta[5], active[5],
            )
        compute_stream.synchronize()
        # Failed expert MUST preserve its sentinel bindings (NOT be overwritten to slot 0!).
        assert int(layer_w13_base[2 * miss_r1 + 0].item()) == sentinel_g
        assert int(layer_w13_base[2 * miss_r1 + 1].item()) == sentinel_u
        assert int(layer_w2_base[miss_r1].item()) == sentinel_d
        # Co-scheduled VRAM hit MUST still bind its exact slot offset.
        expected_hit_base = int(vram_slot_byte_off[state[3][hit_r0]].item()) >> 2
        assert int(layer_w13_base[2 * hit_r0 + 0].item()) == expected_hit_base
    finally:
        worker.stop()
        control.close()


def test_tiered_moe_cuda_unpack_trellismx_and_lazy_ram_writeback(kernel_mod):
    """Verify bit-exact tiered_moe_unpack_trellismx_from_atoms (C in {2,3,6}) + lazy 1x DEV_TO_HOST RAM writeback."""
    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)

    # Part 1: Direct bit-exact parity of tiered_moe_unpack_trellismx_from_atoms across C in {2, 3, 6},
    # multiple rate sizes (k2/p25/k3/k4), AND non-16-byte-aligned row fallback path.
    gen_cpu = torch.Generator().manual_seed(9001)
    hidden = 256
    global_inter = 192  # 12 N-tiles -> divisible by C=2 (6), C=3 (4), C=6 (2)
    for C in (2, 3, 6):
        atom_n_tiles = (global_inter // 16) // C
        for tile_u32 in (16, 20, 24, 32):
            half_atom = (hidden // 16) * atom_n_tiles * tile_u32 * 4
            slab_bytes = 3 * C * half_atom
            raw_cpu = torch.randint(0, 256, (3, slab_bytes), dtype=torch.uint8, generator=gen_cpu)
            raw_gpu = raw_cpu.to(device=device).contiguous()
            dst_gpu = torch.zeros_like(raw_gpu)
            with torch.cuda.stream(compute_stream):
                mod.tiered_moe_unpack_trellismx_from_atoms(raw_gpu, dst_gpu, C, hidden)
            compute_stream.synchronize()
            dst_cpu = dst_gpu.cpu()
            for e in range(3):
                expected = _ref_unpack_trellismx_atoms(raw_cpu[e], atoms_per_expert=C, hidden_size=hidden)
                assert torch.equal(dst_cpu[e], expected), f"mismatch for C={C}, tile_u32={tile_u32}, e={e}"

    # Non-16-byte-aligned row_bytes_atom (row_bytes_atom = 12 B -> uint32 fallback branch in unpack_trellismx.cuh).
    raw_u32 = torch.randint(0, 256, (2, 3 * 2 * (64 // 16) * 12), dtype=torch.uint8, generator=gen_cpu)
    dst_u32 = torch.zeros_like(raw_u32, device=device)
    with torch.cuda.stream(compute_stream):
        mod.tiered_moe_unpack_trellismx_from_atoms(raw_u32.to(device=device), dst_u32, 2, 64)
    compute_stream.synchronize()
    for e in range(2):
        assert torch.equal(dst_u32[e].cpu(), _ref_unpack_trellismx_atoms(raw_u32[e], atoms_per_expert=2, hidden_size=64))

    # Part 2: End-to-end canonical multi-atom (C=2) varrate init + demand + wait_and_bind_p8 + lazy 1x DEV_TO_HOST writeback!
    L, E, C, H = 1, 6, 2, 256
    # Two rate buckets where each atom is 4 KiB- and 12B-aligned and divides evenly by 3*C*(H/16)*4:
    # k_tiles = 16 -> 3 * 2 * 16 * 4 = 384 B; 12288 * 2 = 24576 B (atom=12288 B, row=256 B) and 24576 * 2 = 49152 B (atom=24576 B, row=512 B).
    rate_list = [24576, 49152]
    num_rates = len(rate_list)
    expert_rates = [0, 0, 0, 1, 1, 1]
    disk_extents: list[torch.Tensor] = []
    canonical_expected: list[torch.Tensor] = []
    for e in range(E):
        nb = rate_list[expert_rates[e]]
        ab = nb // C
        atoms = [torch.randint(1, 255, (ab,), dtype=torch.uint8, generator=gen_cpu) for _ in range(C)]
        disk_extents.extend(atoms)
        canonical_expected.append(
            _ref_unpack_trellismx_atoms(torch.cat(atoms, dim=0), atoms_per_expert=C, hidden_size=H)
        )

    total_model_bytes = sum(rate_list[r] for r in expert_rates)
    max_slab = max(rate_list)
    s_active = 2
    # Persistent VRAM holds 1 expert of rate 0 (e=0) and 1 expert of rate 1 (e=3) + 2 bypass slots (2 * max_slab).
    dev_pool_bytes = 2 * max_slab + rate_list[0] + rate_list[1]
    priority_list = [0, 3, 1, 4, 2, 5]

    (
        control,
        device_pool,
        status_out,
        layer_weights,
        _prio,
        vram_slot_byte_off,
        ram_slot_byte_off,
        state,
        canon_meta,
        active,
    ) = _alloc_varrate_harness(
        device=device,
        L=L,
        E=E,
        num_rates=num_rates,
        device_pool_bytes=dev_pool_bytes,
        s_active=s_active,
    )
    priority_order = torch.tensor([priority_list], dtype=torch.int32, device=device)
    expert_rate_all = torch.tensor(expert_rates, dtype=torch.int32, device=device)
    rate_bytes_t = torch.tensor(rate_list, dtype=torch.int64, device=device)
    unpack_scratch = torch.zeros((s_active, max_slab), dtype=torch.uint8, device=device)

    worker = _VarRateHostTransferWorker(
        control=control,
        device_pool=device_pool,
        device_completions=state[1],
        disk_extents=disk_extents,
        host_pool_bytes=total_model_bytes,
    )
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init_varrate(
                state[0], state[1], state[2],
                layer_weights, priority_order,
                expert_rate_all, rate_bytes_t,
                vram_slot_byte_off, ram_slot_byte_off,
                *state[3:],
                status_out,
                L, E, num_rates, L * E, L * E, s_active, s_active,
                *canon_meta,
                device_pool, unpack_scratch, C, H,
            )
        compute_stream.synchronize()
        assert status_out.item() == 0

        # Pre-warmed VRAM experts (e=0 and e=3) must already be unpacked in place with vram_slot_needs_unpack == 0.
        v_slots = state[3].cpu().tolist()
        assert v_slots[0] >= 0 and v_slots[3] >= 0
        assert v_slots[1] == -1 and v_slots[4] == -1
        pool_cpu = device_pool.cpu()
        for e in (0, 3):
            off = int(vram_slot_byte_off[v_slots[e]].item())
            nb = rate_list[expert_rates[e]]
            assert int(canon_meta[5][v_slots[e]].item()) == 0
            assert torch.equal(pool_cpu[off : off + nb], canonical_expected[e])

        # Demand cold expert e=1 (rate 0) twice so admit_score reaches ADMIT_THRESHOLD and admits into persistent VRAM!
        layer_w13_base = torch.zeros((2 * E,), dtype=torch.int64, device=device)
        layer_w2_base = torch.zeros((E,), dtype=torch.int64, device=device)

        def _step_demand_and_bind(e_id: int) -> list[tuple[int, int, int, int, int]]:
            r_ids = torch.tensor([[e_id]], dtype=torch.int32, device=device)
            r_wts = torch.tensor([[1.0]], dtype=torch.float32, device=device)
            o_ids = torch.zeros_like(r_ids)
            o_wts = torch.zeros_like(r_wts)
            c0 = len(worker.commands_seen)
            with torch.cuda.stream(compute_stream):
                mod.tiered_moe_demand_and_remap(
                    *state,
                    r_ids, r_wts, None,
                    o_ids, o_wts,
                    active[0], active[1], active[2], active[3], active[4],
                    0, E, s_active, -1, 0,
                    *canon_meta, active[5],
                    C, 0, 0, None,
                    vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes_t, num_rates, 1,
                )
                mod.tiered_moe_wait_and_bind_p8(
                    state[0], state[1], state[2],
                    state[3], state[4], state[5], state[6], state[9], state[10],
                    state[13], state[16], state[18], state[20],
                    active[0], active[1], active[2], active[3], active[4],
                    vram_slot_byte_off, expert_rate_all, rate_bytes_t,
                    layer_w13_base, layer_w2_base,
                    0, E,
                    canon_meta[0], canon_meta[1], canon_meta[2], canon_meta[3],
                    canon_meta[4], canon_meta[5], active[5],
                    device_pool, unpack_scratch, state[17], ram_slot_byte_off, state[21],
                    C, H, 1,
                )
            compute_stream.synchronize()
            worker.wait_idle()
            # Verify bound slice in device_pool is bit-exact canonical unpacked!
            nb = rate_list[expert_rates[e_id]]
            g_off = int(layer_w13_base[2 * e_id + 0].item()) * 4
            assert torch.equal(device_pool[g_off : g_off + nb].cpu(), canonical_expected[e_id])
            return worker.commands_seen[c0:]

        # Pre-seed admit_score[1] so the very next demand admits e=1 directly into the persistent rate-0 VRAM slot!
        state[12][1] = 2
        rs_e1 = int(state[4][1].item())
        assert rs_e1 >= 0
        assert int(canon_meta[4][rs_e1].item()) == 0  # RAM_FMT_RAW before first promotion

        cmds_promote = _step_demand_and_bind(1)
        assert int(state[3][1].item()) >= 0  # admitted into persistent VRAM slot
        # Must have issued 1 HOST_TO_DEV (raw) + 1 lazy DEV_TO_HOST (canonical writeback)!
        h2d_promote = [c for c in cmds_promote if c[0] == OPCODE_HOST_TO_DEV and c[1] == 1]
        d2h_promote = [c for c in cmds_promote if c[0] == OPCODE_DEV_TO_HOST and c[1] == 1]
        assert len(h2d_promote) == 1
        assert len(d2h_promote) == 1
        assert int(canon_meta[4][rs_e1].item()) == 1  # RAM_FMT_CANONICAL!
        ram_off_e1 = int(ram_slot_byte_off[rs_e1].item())
        assert torch.equal(worker.host_pool[ram_off_e1 : ram_off_e1 + rate_list[0]], canonical_expected[1])

        # Evict e=1 by admitting e=2 into the single rate-0 persistent VRAM slot, then reload e=1 from RAM!
        state[12][2] = 2
        _step_demand_and_bind(2)
        assert int(state[3][1].item()) == -1  # e=1 evicted from VRAM (still in RAM as RAM_FMT_CANONICAL!)

        state[12][1] = 2
        cmds_reload = _step_demand_and_bind(1)
        h2d_reload = [c for c in cmds_reload if c[0] == OPCODE_HOST_TO_DEV and c[1] == 1]
        d2h_reload = [c for c in cmds_reload if c[0] == OPCODE_DEV_TO_HOST and c[1] == 1]
        # Steady-state reload from RAM_FMT_CANONICAL: single H2D, ZERO unpack, ZERO second DEV_TO_HOST!
        assert len(h2d_reload) == 1
        assert len(d2h_reload) == 0
        assert int(canon_meta[5][int(state[3][1].item())].item()) == 0
    finally:
        worker.stop()
        control.close()


@pytest.mark.parametrize("atoms_per_expert", [2, 3, 6])
def test_tiered_moe_cuda_startup_canonicalize_ram_trellismx(kernel_mod, atoms_per_expert: int):
    """Verify startup RAM canonicalization converts 100% of RAM slots to bit-exact canonical layout
    and eliminates runtime unpacks and runtime DEV_TO_HOST writebacks on cold promotions."""
    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)

    L, E = 1, 6
    C = atoms_per_expert
    H = 32
    k_tiles = H // 16
    atom_r0 = 4096 * 3 * k_tiles
    atom_r1 = 8192 * 3 * k_tiles
    rate_list = [C * atom_r0, C * atom_r1]
    num_rates = 2
    expert_rates = [0, 0, 0, 1, 1, 1]

    gen_cpu = torch.Generator().manual_seed(9900 + C)
    disk_extents: list[torch.Tensor] = []
    canonical_expected: list[torch.Tensor] = []
    for e in range(E):
        ab = rate_list[expert_rates[e]] // C
        atoms = [torch.randint(1, 255, (ab,), dtype=torch.uint8, generator=gen_cpu) for _ in range(C)]
        disk_extents.extend(atoms)
        canonical_expected.append(
            _ref_unpack_trellismx_atoms(torch.cat(atoms, dim=0), atoms_per_expert=C, hidden_size=H)
        )

    total_model_bytes = sum(rate_list[r] for r in expert_rates)
    max_slab = max(rate_list)
    s_active = 2
    dev_pool_bytes = 2 * max_slab + rate_list[0] + rate_list[1]
    priority_list = [0, 3, 1, 4, 2, 5]

    (
        control,
        device_pool,
        status_out,
        layer_weights,
        _prio,
        vram_slot_byte_off,
        ram_slot_byte_off,
        state,
        canon_meta,
        active,
    ) = _alloc_varrate_harness(
        device=device,
        L=L,
        E=E,
        num_rates=num_rates,
        device_pool_bytes=dev_pool_bytes,
        s_active=s_active,
    )
    priority_order = torch.tensor([priority_list], dtype=torch.int32, device=device)
    expert_rate_all = torch.tensor(expert_rates, dtype=torch.int32, device=device)
    rate_bytes_t = torch.tensor(rate_list, dtype=torch.int64, device=device)
    unpack_scratch = torch.zeros((s_active, max_slab), dtype=torch.uint8, device=device)

    worker = _VarRateHostTransferWorker(
        control=control,
        device_pool=device_pool,
        device_completions=state[1],
        disk_extents=disk_extents,
        host_pool_bytes=total_model_bytes,
    )
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init_varrate(
                state[0], state[1], state[2],
                layer_weights, priority_order,
                expert_rate_all, rate_bytes_t,
                vram_slot_byte_off, ram_slot_byte_off,
                *state[3:],
                status_out,
                L, E, num_rates, L * E, L * E, s_active, s_active,
                *canon_meta,
                device_pool, unpack_scratch, C, H, 1,
            )
        compute_stream.synchronize()
        worker.wait_idle()
        assert status_out.item() == 0

        # ALL E RAM slots (both VRAM-backed e=0,3 and RAM-only e=1,2,4,5) MUST be RAM_FMT_CANONICAL (1)
        # and hold bit-exact canonical unpacked bytes in Host RAM right after startup!
        for e in range(E):
            rs = int(state[4][e].item())
            assert rs >= 0
            assert int(canon_meta[4][rs].item()) == 1, f"e={e} rs={rs} not canonical!"
            off = int(ram_slot_byte_off[rs].item())
            nb = rate_list[expert_rates[e]]
            assert torch.equal(worker.host_pool[off : off + nb], canonical_expected[e])

        # Cold promotion of RAM-only expert e=1 MUST issue 1 H2D, 0 D2H, and needs_unpack == 0!
        layer_w13_base = torch.zeros((2 * E,), dtype=torch.int64, device=device)
        layer_w2_base = torch.zeros((E,), dtype=torch.int64, device=device)
        state[12][1] = 2
        c0 = len(worker.commands_seen)
        r_ids = torch.tensor([[1]], dtype=torch.int32, device=device)
        r_wts = torch.tensor([[1.0]], dtype=torch.float32, device=device)
        o_ids = torch.zeros_like(r_ids)
        o_wts = torch.zeros_like(r_wts)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_demand_and_remap(
                *state,
                r_ids, r_wts, None,
                o_ids, o_wts,
                active[0], active[1], active[2], active[3], active[4],
                0, E, s_active, -1, 0,
                *canon_meta, active[5],
                C, 0, 0, None,
                vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes_t, num_rates, 1,
            )
            mod.tiered_moe_wait_and_bind_p8(
                state[0], state[1], state[2],
                state[3], state[4], state[5], state[6], state[9], state[10],
                state[13], state[16], state[18], state[20],
                active[0], active[1], active[2], active[3], active[4],
                vram_slot_byte_off, expert_rate_all, rate_bytes_t,
                layer_w13_base, layer_w2_base,
                0, E,
                canon_meta[0], canon_meta[1], canon_meta[2], canon_meta[3],
                canon_meta[4], canon_meta[5], active[5],
                device_pool, unpack_scratch, state[17], ram_slot_byte_off, state[21],
                C, H, 1,
            )
        compute_stream.synchronize()
        worker.wait_idle()
        cmds = worker.commands_seen[c0:]
        assert len([c for c in cmds if c[0] == OPCODE_HOST_TO_DEV and c[1] == 1]) == 1
        assert len([c for c in cmds if c[0] == OPCODE_DEV_TO_HOST]) == 0
        g_off = int(layer_w13_base[2 * 1 + 0].item()) * 4
        assert torch.equal(device_pool[g_off : g_off + rate_list[0]].cpu(), canonical_expected[1])
    finally:
        worker.stop()
        control.close()


@pytest.mark.parametrize("atoms_per_expert", [1, 2])
@pytest.mark.parametrize("double_buffered", [False, True])
def test_tiered_moe_cuda_trellis_resident_first_tiled_waves(kernel_mod, atoms_per_expert: int, double_buffered: bool):
    """Verify resident-first Pass-0 + overlapped Cold Waves + conditional BF16 accumulate for TrellisMX P8."""
    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)

    L, E = 1, 8
    C = atoms_per_expert
    H = 32
    k_tiles = H // 16
    atom_tiles = 64
    rate_list = [
        3 * C * k_tiles * atom_tiles * 64,
        3 * C * k_tiles * atom_tiles * 128,
    ]
    expert_rates = [0, 0, 0, 0, 1, 1, 1, 1]
    num_rates = 2

    gen = torch.Generator().manual_seed(9876 + C * 17 + int(double_buffered))
    disk_extents: list[torch.Tensor] = []
    canonical_expected: list[torch.Tensor] = []
    for e in range(E):
        nb = rate_list[expert_rates[e]]
        ab = nb // C
        atoms = [torch.randint(1, 255, (ab,), dtype=torch.uint8, generator=gen) for _ in range(C)]
        disk_extents.extend(atoms)
        if C == 1:
            canonical_expected.append(atoms[0])
        else:
            canonical_expected.append(
                _ref_unpack_trellismx_atoms(torch.cat(atoms, dim=0), atoms_per_expert=C, hidden_size=H)
            )

    total_model_bytes = sum(rate_list[r] for r in expert_rates)
    max_slab = max(rate_list)
    wave_cap = 2
    bypass_slots = (2 * wave_cap) if double_buffered else wave_cap
    # Persistent VRAM holds 2 experts (e=0 rate 0, e=4 rate 1) + bypass_slots.
    dev_pool_bytes = bypass_slots * max_slab + rate_list[0] + rate_list[1]
    priority_list = [0, 4, 1, 5, 2, 6, 3, 7]

    (
        control,
        device_pool,
        status_out,
        layer_weights,
        _prio,
        vram_slot_byte_off,
        ram_slot_byte_off,
        state,
        canon_meta,
        active,
    ) = _alloc_varrate_harness(
        device=device,
        L=L,
        E=E,
        num_rates=num_rates,
        device_pool_bytes=dev_pool_bytes,
        s_active=bypass_slots,
    )
    priority_order = torch.tensor([priority_list], dtype=torch.int32, device=device)
    expert_rate_all = torch.tensor(expert_rates, dtype=torch.int32, device=device)
    rate_bytes_t = torch.tensor(rate_list, dtype=torch.int64, device=device)
    unpack_scratch = torch.zeros((bypass_slots, max_slab), dtype=torch.uint8, device=device)

    wave_buf_len = 2 * wave_cap
    cold_experts = torch.zeros((E,), dtype=torch.int32, device=device)
    cold_count = torch.zeros((1,), dtype=torch.int32, device=device)
    active_flag = torch.zeros((1,), dtype=torch.int32, device=device)
    wave_slots = torch.full((wave_buf_len,), -1, dtype=torch.int32, device=device)
    wave_comp = torch.full((wave_buf_len,), -1, dtype=torch.int32, device=device)
    wave_cookies = torch.zeros((wave_buf_len,), dtype=torch.int64, device=device)
    wave_rslots = torch.full((wave_buf_len,), -1, dtype=torch.int32, device=device)
    wave_n_cmds = torch.zeros((wave_buf_len,), dtype=torch.uint8, device=device)
    layer_w13_base = torch.zeros((2 * E,), dtype=torch.int64, device=device)
    layer_w2_base = torch.zeros((E,), dtype=torch.int64, device=device)

    worker = _VarRateHostTransferWorker(
        control=control,
        device_pool=device_pool,
        device_completions=state[1],
        disk_extents=disk_extents,
        host_pool_bytes=total_model_bytes,
    )
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init_varrate(
                state[0], state[1], state[2],
                layer_weights, priority_order,
                expert_rate_all, rate_bytes_t,
                vram_slot_byte_off, ram_slot_byte_off,
                *state[3:],
                status_out,
                L, E, num_rates, L * E, L * E, bypass_slots, bypass_slots,
                *canon_meta,
                device_pool, unpack_scratch, C, H,
            )
        compute_stream.synchronize()
        assert status_out.item() == 0

        # Route 4 tokens across both resident (0, 4) and 5 cold experts (1, 2, 5, 6, 7) -> 3 waves of wave_cap=2 + 1 empty wave!
        r_ids = torch.tensor([[0, 1, 2], [4, 5, 6], [0, 7, 1], [4, 2, 7]], dtype=torch.int32, device=device)
        r_wts = torch.tensor(
            [[0.5, 0.3, 0.2], [0.4, 0.4, 0.2], [0.6, 0.2, 0.2], [0.5, 0.25, 0.25]],
            dtype=torch.float32,
            device=device,
        )
        pass0_ids = torch.full_like(r_ids, -1)
        pass0_wts = torch.zeros_like(r_wts)
        wave_ids = torch.full_like(r_ids, -1)
        wave_wts = torch.zeros_like(r_wts)

        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_trellis_tiled_plan(
                *state,
                r_ids, r_wts, None,
                pass0_ids, pass0_wts,
                cold_experts, cold_count,
                wave_slots, wave_comp, wave_cookies, wave_rslots,
                vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes_t,
                layer_w13_base, layer_w2_base,
                0, E, wave_cap,
                *canon_meta, wave_n_cmds, C,
            )
        compute_stream.synchronize()

        # Pass 0 must contain ONLY resident hits (0, 4) with bit-exact bound pointers!
        assert int(cold_count.item()) == 5
        assert cold_experts[:5].cpu().tolist() == [1, 2, 5, 6, 7]
        p0_list = pass0_ids.cpu().tolist()
        assert p0_list == [[0, -1, -1], [4, -1, -1], [0, -1, -1], [4, -1, -1]]
        for e in (0, 4):
            nb = rate_list[expert_rates[e]]
            g_off = int(layer_w13_base[2 * e + 0].item()) * 4
            assert torch.equal(device_pool[g_off : g_off + nb].cpu(), canonical_expected[e])

        # Partition coverage: Pass 0 + Waves 0..3 must reconstruct r_ids & r_wts exactly once, with Wave 3 empty!
        seen_mask = (pass0_ids >= 0).clone()
        acc_bf16 = torch.ones((4, 37), dtype=torch.bfloat16, device=device)
        expected_waves = [[1, 2], [5, 6], [7], []]
        for w_idx, exp_list in enumerate(expected_waves):
            with torch.cuda.stream(compute_stream):
                mod.tiered_moe_trellis_tiled_wave_prepare(
                    state[0], state[1], state[2],
                    state[3], state[4], state[5], state[6],
                    state[13], state[14], state[15], state[16], state[17],
                    state[18], state[19], state[20], state[21],
                    r_ids, r_wts, None,
                    wave_ids, wave_wts,
                    active_flag,
                    active[0], active[1], active[2],
                    cold_experts, cold_count,
                    wave_slots, wave_comp, wave_cookies, wave_rslots,
                    vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes_t,
                    layer_w13_base, layer_w2_base,
                    0, E, w_idx, wave_cap,
                    canon_meta[0], canon_meta[1], canon_meta[2],
                    canon_meta[4], canon_meta[5], wave_n_cmds,
                    device_pool if C > 1 else None,
                    unpack_scratch if C > 1 else None,
                    C, H, 1 if C > 1 else 0,
                )
            compute_stream.synchronize()
            if not exp_list:
                assert int(active_flag.item()) == 0
                assert int(active[0].item()) == 0
                assert (wave_ids == -1).all().item()
                before = acc_bf16.clone()
                poison = torch.full_like(acc_bf16, 99.0)
                with torch.cuda.stream(compute_stream):
                    mod.tiered_moe_add_bf16_if_active(acc_bf16, poison, active_flag)
                compute_stream.synchronize()
                assert torch.equal(acc_bf16, before)
            else:
                assert int(active_flag.item()) == 1
                assert int(active[0].item()) == len(exp_list)
                w_mask = wave_ids >= 0
                assert not (seen_mask & w_mask).any().item()
                seen_mask |= w_mask
                assert sorted(set(wave_ids[w_mask].cpu().tolist())) == exp_list
                for e in exp_list:
                    nb = rate_list[expert_rates[e]]
                    g_off = int(layer_w13_base[2 * e + 0].item()) * 4
                    assert torch.equal(device_pool[g_off : g_off + nb].cpu(), canonical_expected[e])
                delta = torch.full_like(acc_bf16, 2.0)
                before = acc_bf16.clone()
                with torch.cuda.stream(compute_stream):
                    mod.tiered_moe_add_bf16_if_active(acc_bf16, delta, active_flag)
                compute_stream.synchronize()
                assert torch.equal(acc_bf16, (before.float() + 2.0).to(torch.bfloat16))
        assert seen_mask.all().item()
        assert torch.all(acc_bf16 == 7.0).item()
    finally:
        worker.stop()
        control.close()


def test_tiered_moe_cuda_p8_wait_and_unpack_failed_submission_and_abort_safety(kernel_mod):
    """Verify P8 wait_and_bind and all four multi-atom unpack kernels (phase1, phase2, overflow, finish)
    are OOB-safe on !submitted (-1) slots and invalidate + skip partial unpack on worker abort."""
    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)

    L, E = 1, 4
    C = 2
    H = 32
    k_tiles = H // 16
    atom_r0 = 4096 * 3 * k_tiles
    atom_r1 = 8192 * 3 * k_tiles
    rate_list = [C * atom_r0, C * atom_r1]
    num_rates = 2
    expert_rates = [0, 0, 1, 1]

    gen = torch.Generator().manual_seed(4242)
    raw_slabs: list[torch.Tensor] = []
    disk_extents: list[torch.Tensor] = []
    canonical_expected: list[torch.Tensor] = []
    for e in range(E):
        ab = rate_list[expert_rates[e]] // C
        atoms = [torch.randint(1, 255, (ab,), dtype=torch.uint8, generator=gen) for _ in range(C)]
        disk_extents.extend(atoms)
        raw_cat = torch.cat(atoms, dim=0)
        raw_slabs.append(raw_cat)
        canonical_expected.append(_ref_unpack_trellismx_atoms(raw_cat, atoms_per_expert=C, hidden_size=H))

    total_model_bytes = sum(rate_list[r] for r in expert_rates)
    max_slab = max(rate_list)
    s_active = 4
    # Persistent slots for e=0,1,2,3 plus bypass slots so we can exercise scratch overflow (scratch_slots=1).
    dev_pool_bytes = total_model_bytes + 2 * max_slab

    (
        control,
        device_pool,
        status_out,
        layer_weights,
        priority_order,
        vram_slot_byte_off,
        ram_slot_byte_off,
        state,
        canon_meta,
        active,
    ) = _alloc_varrate_harness(
        device=device,
        L=L,
        E=E,
        num_rates=num_rates,
        device_pool_bytes=dev_pool_bytes,
        s_active=s_active,
    )
    expert_rate_all = torch.tensor(expert_rates, dtype=torch.int32, device=device)
    rate_bytes_t = torch.tensor(rate_list, dtype=torch.int64, device=device)
    # scratch_slots=1 forces phase1+phase2 on the first slot AND overflow on the second slot!
    unpack_scratch = torch.zeros((1, max_slab), dtype=torch.uint8, device=device)
    layer_w13_base = torch.zeros((2 * E,), dtype=torch.int64, device=device)
    layer_w2_base = torch.zeros((E,), dtype=torch.int64, device=device)

    worker = _VarRateHostTransferWorker(
        control=control,
        device_pool=device_pool,
        device_completions=state[1],
        disk_extents=disk_extents,
        host_pool_bytes=total_model_bytes,
    )
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init_varrate(
                state[0], state[1], state[2],
                layer_weights, priority_order,
                expert_rate_all, rate_bytes_t,
                vram_slot_byte_off, ram_slot_byte_off,
                *state[3:],
                status_out,
                L, E, num_rates, L * E, L * E, 2, s_active,
                *canon_meta,
                device_pool, unpack_scratch, C, H, 0,
            )
        compute_stream.synchronize()
        worker.wait_idle()
        assert status_out.item() == 0

        # Ensure dir_meta[12] (full_res) is 0 so the wait + unpack paths execute.
        state[2][12] = 0

        # Sub-case A: !submitted entry (gather_src_slots[0] = -1, wait_comp_slots[0] = -1) alongside
        # two valid raw slots needing unpack (forcing phase1, phase2, overflow, AND finish to all scan -1).
        s1 = int(state[3][1].item())
        s2 = int(state[3][2].item())
        assert s1 >= 0 and s2 >= 0
        off1 = int(vram_slot_byte_off[s1].item())
        off2 = int(vram_slot_byte_off[s2].item())
        device_pool[off1 : off1 + rate_list[expert_rates[1]]].copy_(raw_slabs[1].to(device))
        device_pool[off2 : off2 + rate_list[expert_rates[2]]].copy_(raw_slabs[2].to(device))
        canon_meta[5][s1] = 1
        canon_meta[5][s2] = 1

        sentinel_g, sentinel_u, sentinel_d = 0x11111, 0x22222, 0x33333
        layer_w13_base[0] = sentinel_g
        layer_w13_base[1] = sentinel_u
        layer_w2_base[0] = sentinel_d

        active[0].fill_(3)
        active[1][:3] = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)
        active[2][:3] = torch.tensor([-1, s1, s2], dtype=torch.int32, device=device)
        active[3][:3] = torch.tensor([-1, -1, -1], dtype=torch.int32, device=device)
        active[4][:3] = 0
        active[5][:3] = 1

        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_wait_and_bind_p8(
                state[0], state[1], state[2],
                state[3], state[4], state[5], state[6], state[9], state[10],
                state[13], state[16], state[18], state[20],
                active[0], active[1], active[2], active[3], active[4],
                vram_slot_byte_off, expert_rate_all, rate_bytes_t,
                layer_w13_base, layer_w2_base,
                0, E,
                canon_meta[0], canon_meta[1], canon_meta[2], canon_meta[3],
                canon_meta[4], canon_meta[5], active[5],
                device_pool, unpack_scratch, state[17], ram_slot_byte_off, state[21],
                C, H, 0,
            )
        compute_stream.synchronize()

        # !submitted expert 0 keeps its sentinel bindings and -1 src slot; experts 1 & 2 unpack bit-exact.
        assert int(active[2][0].item()) == -1
        assert int(layer_w13_base[0].item()) == sentinel_g
        assert int(layer_w13_base[1].item()) == sentinel_u
        assert int(layer_w2_base[0].item()) == sentinel_d
        assert int(canon_meta[5][s1].item()) == 0
        assert int(canon_meta[5][s2].item()) == 0
        assert torch.equal(device_pool[off1 : off1 + rate_list[expert_rates[1]]].cpu(), canonical_expected[1])
        assert torch.equal(device_pool[off2 : off2 + rate_list[expert_rates[2]]].cpu(), canonical_expected[2])

        # Sub-case B: worker abort (STATE_STOPPED) during wait_cookie_group with vram_slot_needs_unpack == 1.
        # Must invalidate inflight/owner/comp state, set gather_src_slots[u] = -1, preserve sentinels,
        # and NOT unpack poison bytes in place or clear vram_slot_needs_unpack!
        worker.stop()
        s_abort = int(state[3][3].item())
        assert s_abort >= 0
        off_abort = int(vram_slot_byte_off[s_abort].item())
        nb_abort = rate_list[expert_rates[3]]
        poison_bytes = torch.full((nb_abort,), 0xA5, dtype=torch.uint8)
        device_pool[off_abort : off_abort + nb_abort].copy_(poison_bytes.to(device))
        canon_meta[5][s_abort] = 1

        abort_cs = 2
        rhit_abort = 0
        state[4][3] = rhit_abort       # ram_slot[3] (HOST_TO_DEV source slot)
        state[5][3] = s_abort          # inflight_slot[3]
        state[6][3] = 0              # inflight_is_bypass[3]
        state[13][s_abort] = 3       # vram_owner[s_abort]
        state[16][s_abort] = abort_cs  # vram_slot_comp[s_abort]
        state[20][rhit_abort] = abort_cs  # ram_slot_comp[rhit_abort] (HOST_TO_DEV in-flight)
        canon_meta[0][s_abort] = 2   # vram_slot_n_cmds[s_abort]
        canon_meta[1][rhit_abort] = 2  # ram_slot_n_cmds[rhit_abort]
        canon_meta[2][3] = 2         # inflight_n_cmds[3]

        layer_w13_base[2 * 3 + 0] = 0x44444
        layer_w13_base[2 * 3 + 1] = 0x55555
        layer_w2_base[3] = 0x66666

        active[0].fill_(1)
        active[1][0] = 3
        active[2][0] = s_abort
        active[3][0] = abort_cs
        active[4][0] = int(state[2][9].item()) + 999999
        active[5][0] = 2

        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_wait_and_bind_p8(
                state[0], state[1], state[2],
                state[3], state[4], state[5], state[6], state[9], state[10],
                state[13], state[16], state[18], state[20],
                active[0], active[1], active[2], active[3], active[4],
                vram_slot_byte_off, expert_rate_all, rate_bytes_t,
                layer_w13_base, layer_w2_base,
                0, E,
                canon_meta[0], canon_meta[1], canon_meta[2], canon_meta[3],
                canon_meta[4], canon_meta[5], active[5],
                device_pool, unpack_scratch, state[17], ram_slot_byte_off, state[21],
                C, H, 0,
            )
        compute_stream.synchronize()

        assert int(active[2][0].item()) == -1
        assert int(state[5][3].item()) == -1
        assert int(state[3][3].item()) == -1
        assert int(state[13][s_abort].item()) == -1
        assert int(state[16][s_abort].item()) == -1
        assert int(state[20][rhit_abort].item()) == -1
        assert int(canon_meta[0][s_abort].item()) == 0
        assert int(canon_meta[1][rhit_abort].item()) == 0
        assert int(canon_meta[2][3].item()) == 0
        assert int(canon_meta[5][s_abort].item()) == 1
        assert torch.equal(device_pool[off_abort : off_abort + nb_abort].cpu(), poison_bytes)
        assert int(layer_w13_base[2 * 3 + 0].item()) == 0x44444
        assert int(layer_w13_base[2 * 3 + 1].item()) == 0x55555
        assert int(layer_w2_base[3].item()) == 0x66666
    finally:
        worker.stop()
        control.close()


def test_tiered_moe_cuda_trellis_wave_prepare_failed_slot_and_abort_protects_slot0(kernel_mod):
    """Verify failed/aborted TrellisMX prefill wave entries write gather_src_slots = -1 (never slot 0),
    clear active_flag when all experts in a wave fail, and leave persistent VRAM slot 0 untouched."""
    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)

    L, E = 1, 8
    C = 2
    H = 32
    k_tiles = H // 16
    atom_tiles = 64
    rate_list = [
        3 * C * k_tiles * atom_tiles * 64,
        3 * C * k_tiles * atom_tiles * 128,
    ]
    expert_rates = [0, 0, 0, 0, 1, 1, 1, 1]
    num_rates = 2

    gen = torch.Generator().manual_seed(7771)
    raw_slabs: list[torch.Tensor] = []
    disk_extents: list[torch.Tensor] = []
    canonical_expected: list[torch.Tensor] = []
    for e in range(E):
        ab = rate_list[expert_rates[e]] // C
        atoms = [torch.randint(1, 255, (ab,), dtype=torch.uint8, generator=gen) for _ in range(C)]
        disk_extents.extend(atoms)
        raw_cat = torch.cat(atoms, dim=0)
        raw_slabs.append(raw_cat)
        canonical_expected.append(_ref_unpack_trellismx_atoms(raw_cat, atoms_per_expert=C, hidden_size=H))

    total_model_bytes = sum(rate_list[r] for r in expert_rates)
    max_slab = max(rate_list)
    wave_cap = 2
    bypass_slots = 2 * wave_cap
    dev_pool_bytes = bypass_slots * max_slab + rate_list[0] + rate_list[1]
    assert dev_pool_bytes < total_model_bytes
    priority_list = [0, 4, 1, 5, 2, 6, 3, 7]

    (
        control,
        device_pool,
        status_out,
        layer_weights,
        _prio,
        vram_slot_byte_off,
        ram_slot_byte_off,
        state,
        canon_meta,
        active,
    ) = _alloc_varrate_harness(
        device=device,
        L=L,
        E=E,
        num_rates=num_rates,
        device_pool_bytes=dev_pool_bytes,
        s_active=bypass_slots,
    )
    priority_order = torch.tensor([priority_list], dtype=torch.int32, device=device)
    expert_rate_all = torch.tensor(expert_rates, dtype=torch.int32, device=device)
    rate_bytes_t = torch.tensor(rate_list, dtype=torch.int64, device=device)
    unpack_scratch = torch.zeros((bypass_slots, max_slab), dtype=torch.uint8, device=device)

    wave_buf_len = 2 * wave_cap
    cold_experts = torch.tensor([1, 5, 2, 6, 3, 7, 0, 0], dtype=torch.int32, device=device)
    cold_count = torch.tensor([2], dtype=torch.int32, device=device)
    active_flag = torch.tensor([1], dtype=torch.int32, device=device)
    wave_slots = torch.full((wave_buf_len,), -1, dtype=torch.int32, device=device)
    wave_comp = torch.full((wave_buf_len,), -1, dtype=torch.int32, device=device)
    wave_cookies = torch.zeros((wave_buf_len,), dtype=torch.int64, device=device)
    wave_rslots = torch.full((wave_buf_len,), -1, dtype=torch.int32, device=device)
    wave_n_cmds = torch.zeros((wave_buf_len,), dtype=torch.uint8, device=device)
    layer_w13_base = torch.zeros((2 * E,), dtype=torch.int64, device=device)
    layer_w2_base = torch.zeros((E,), dtype=torch.int64, device=device)

    worker = _VarRateHostTransferWorker(
        control=control,
        device_pool=device_pool,
        device_completions=state[1],
        disk_extents=disk_extents,
        host_pool_bytes=total_model_bytes,
    )
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init_varrate(
                state[0], state[1], state[2],
                layer_weights, priority_order,
                expert_rate_all, rate_bytes_t,
                vram_slot_byte_off, ram_slot_byte_off,
                *state[3:],
                status_out,
                L, E, num_rates, L * E, L * E, bypass_slots, bypass_slots,
                *canon_meta,
                device_pool, unpack_scratch, C, H, 0,
            )
        compute_stream.synchronize()
        worker.wait_idle()
        assert status_out.item() == 0
        assert int(state[2][12].item()) == 0  # must be offloaded (not full_res) so cold waves run

        # Arm persistent slot 0 corruption detector: mark slot 0 needs_unpack=1 and snapshot its bytes.
        slot0_off = int(vram_slot_byte_off[0].item())
        slot0_len = rate_list[0]
        slot0_before = device_pool[slot0_off : slot0_off + slot0_len].cpu().clone()
        canon_meta[5][0] = 1

        r_ids = torch.tensor([[1, 5], [5, 1]], dtype=torch.int32, device=device)
        r_wts = torch.tensor([[0.6, 0.4], [0.7, 0.3]], dtype=torch.float32, device=device)
        wave_ids = torch.full_like(r_ids, 99)
        wave_wts = torch.full_like(r_wts, 99.0)

        # Sub-case A: all wave entries failed submission (wave_slots == -1).
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_trellis_tiled_wave_prepare(
                state[0], state[1], state[2],
                state[3], state[4], state[5], state[6],
                state[13], state[14], state[15], state[16], state[17],
                state[18], state[19], state[20], state[21],
                r_ids, r_wts, None,
                wave_ids, wave_wts,
                active_flag,
                active[0], active[1], active[2],
                cold_experts, cold_count,
                wave_slots, wave_comp, wave_cookies, wave_rslots,
                vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes_t,
                layer_w13_base, layer_w2_base,
                0, E, 0, wave_cap,
                canon_meta[0], canon_meta[1], canon_meta[2],
                canon_meta[4], canon_meta[5], wave_n_cmds,
                device_pool, unpack_scratch, C, H, 0,
            )
        compute_stream.synchronize()

        assert int(active_flag.item()) == 0
        assert int(active[0].item()) == 0
        assert active[2][:2].cpu().tolist() == [-1, -1]
        assert (wave_ids == -1).all().item()
        assert (wave_wts == 0.0).all().item()
        assert int(canon_meta[5][0].item()) == 1
        assert torch.equal(device_pool[slot0_off : slot0_off + slot0_len].cpu(), slot0_before)

        # Sub-case B: mixed wave where u=0 succeeds (bypass slot ready for unpack) and u=1 aborts on STATE_STOPPED.
        worker.stop()
        bypass_base = int(state[2][5].item())
        ok_slot = bypass_base
        fail_slot = bypass_base + 1
        ok_off = int(vram_slot_byte_off[ok_slot].item())
        fail_off = int(vram_slot_byte_off[fail_slot].item())
        device_pool[ok_off : ok_off + rate_list[expert_rates[1]]].copy_(raw_slabs[1].to(device))
        poison_fail = torch.full((rate_list[expert_rates[5]],), 0x5A, dtype=torch.uint8)
        device_pool[fail_off : fail_off + rate_list[expert_rates[5]]].copy_(poison_fail.to(device))
        canon_meta[5][ok_slot] = 1
        canon_meta[5][fail_slot] = 1

        fail_cs = 3
        state[16][fail_slot] = fail_cs
        canon_meta[0][fail_slot] = 2
        wave_slots[0] = ok_slot
        wave_comp[0] = -1
        wave_cookies[0] = 0
        wave_n_cmds[0] = 0
        wave_slots[1] = fail_slot
        wave_comp[1] = fail_cs
        wave_cookies[1] = int(state[2][9].item()) + 999999
        wave_n_cmds[1] = 2

        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_trellis_tiled_wave_prepare(
                state[0], state[1], state[2],
                state[3], state[4], state[5], state[6],
                state[13], state[14], state[15], state[16], state[17],
                state[18], state[19], state[20], state[21],
                r_ids, r_wts, None,
                wave_ids, wave_wts,
                active_flag,
                active[0], active[1], active[2],
                cold_experts, cold_count,
                wave_slots, wave_comp, wave_cookies, wave_rslots,
                vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes_t,
                layer_w13_base, layer_w2_base,
                0, E, 0, wave_cap,
                canon_meta[0], canon_meta[1], canon_meta[2],
                canon_meta[4], canon_meta[5], wave_n_cmds,
                device_pool, unpack_scratch, C, H, 0,
            )
        compute_stream.synchronize()

        assert int(active_flag.item()) == 1
        assert int(active[0].item()) == 2
        assert active[2][:2].cpu().tolist() == [ok_slot, -1]
        assert int(wave_slots[1].item()) == -1
        assert int(state[16][fail_slot].item()) == -1
        assert int(canon_meta[0][fail_slot].item()) == 0
        assert int(canon_meta[5][ok_slot].item()) == 0
        assert int(canon_meta[5][fail_slot].item()) == 1
        assert torch.equal(device_pool[ok_off : ok_off + rate_list[expert_rates[1]]].cpu(), canonical_expected[1])
        assert torch.equal(device_pool[fail_off : fail_off + rate_list[expert_rates[5]]].cpu(), poison_fail)
        # Only expert 1 remains routed; aborted expert 5 is masked out.
        assert wave_ids.cpu().tolist() == [[1, -1], [-1, 1]]
        assert torch.allclose(wave_wts.cpu(), torch.tensor([[0.6, 0.0], [0.0, 0.3]]))
        # Persistent slot 0 remained completely untouched.
        assert int(canon_meta[5][0].item()) == 1
        assert torch.equal(device_pool[slot0_off : slot0_off + slot0_len].cpu(), slot0_before)
    finally:
        worker.stop()
        control.close()


def test_tiered_moe_cuda_completion_error_bit_aborts_wait_done_and_acquire(kernel_mod):
    """Verify bit-63 COMPLETION_ERROR_BIT fault sentinels (even with worker_state == STATE_RUNNING)
    cause wait_cookie, slot_group_done, and acquire_cookie_group to return false rather than
    satisfying unsigned `<` polls, promoting corrupted slots, or reusing poisoned completion slots."""
    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)

    L, E = 1, 4
    C = 2
    H = 32
    k_tiles = H // 16
    atom_r0 = 4096 * 3 * k_tiles
    atom_r1 = 8192 * 3 * k_tiles
    rate_list = [C * atom_r0, C * atom_r1]
    num_rates = 2
    expert_rates = [0, 0, 1, 1]

    gen = torch.Generator().manual_seed(9090)
    disk_extents: list[torch.Tensor] = []
    for e in range(E):
        ab = rate_list[expert_rates[e]] // C
        disk_extents.extend(
            torch.randint(1, 255, (ab,), dtype=torch.uint8, generator=gen) for _ in range(C)
        )

    total_model_bytes = sum(rate_list[r] for r in expert_rates)
    max_slab = max(rate_list)
    s_active = 4
    dev_pool_bytes = total_model_bytes + 2 * max_slab

    (
        control,
        device_pool,
        status_out,
        layer_weights,
        priority_order,
        vram_slot_byte_off,
        ram_slot_byte_off,
        state,
        canon_meta,
        active,
    ) = _alloc_varrate_harness(
        device=device,
        L=L,
        E=E,
        num_rates=num_rates,
        device_pool_bytes=dev_pool_bytes,
        s_active=s_active,
    )
    expert_rate_all = torch.tensor(expert_rates, dtype=torch.int32, device=device)
    rate_bytes_t = torch.tensor(rate_list, dtype=torch.int64, device=device)
    unpack_scratch = torch.zeros((2, max_slab), dtype=torch.uint8, device=device)
    layer_w13_base = torch.zeros((2 * E,), dtype=torch.int64, device=device)
    layer_w2_base = torch.zeros((E,), dtype=torch.int64, device=device)
    dev_comp = state[1]
    comp_slots = int(dev_comp.numel())

    worker = _VarRateHostTransferWorker(
        control=control,
        device_pool=device_pool,
        device_completions=dev_comp,
        disk_extents=disk_extents,
        host_pool_bytes=total_model_bytes,
    )
    worker.start()

    try:
        # Signed int64 bit-pattern of (1ULL << 63) | ErrorCode::IoFailure(9).
        err_io = -((1 << 63) - 9)
        assert (err_io & ((1 << 64) - 1)) == ((1 << 63) | 9)

        # Run clean init so directory metadata is valid for wait/done/acquire checks.
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init_varrate(
                state[0], state[1], state[2],
                layer_weights, priority_order,
                expert_rate_all, rate_bytes_t,
                vram_slot_byte_off, ram_slot_byte_off,
                *state[3:],
                status_out,
                L, E, num_rates, L * E, L * E, 2, s_active,
                *canon_meta,
                device_pool, unpack_scratch, C, H, 0,
            )
        compute_stream.synchronize()
        worker.wait_idle()
        assert int(status_out.item()) == 0
        state[2][12] = 0  # disable full_res fast path so wait/slot_group_done/acquire paths execute

        # Sub-case 1: acquire_cookie_group rejects a poisoned demand completion slot (bit 63 set)
        # while worker_state remains STATE_RUNNING -> demand_and_remap refuses to submit on it.
        half_comp = comp_slots >> 1
        dem_cur = int(state[2][11].item()) & 0xFFFFFFFF
        next_dem_slot = dem_cur % half_comp
        dev_comp[next_dem_slot] = err_io
        e_acq = 1
        s_acq = int(state[3][e_acq].item())
        assert s_acq >= 0
        state[3][e_acq] = -1   # force demand miss on e_acq
        state[4][e_acq] = -1   # no RAM copy
        state[13][s_acq] = -1  # free VRAM slot so victim selection succeeds
        tail_before = struct.unpack_from("<Q", control.host_view.numpy(), 64)[0]
        route_ids = torch.tensor([[e_acq]], dtype=torch.int32, device=device)
        route_wts = torch.tensor([[1.0]], dtype=torch.float32, device=device)
        out_local_ids = torch.full((1, 1), -1, dtype=torch.int32, device=device)
        out_wts = torch.zeros((1, 1), dtype=torch.float32, device=device)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_demand_and_remap(
                state[0], state[1], state[2],
                *state[3:],
                route_ids, route_wts, None,
                out_local_ids, out_wts,
                *active[:5],
                0, E, s_active, -1, -1,
                canon_meta[0], canon_meta[1], canon_meta[2], canon_meta[3],
                canon_meta[4], canon_meta[5], active[5],
                C, 0, 0,
                None,
                vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes_t,
                num_rates, 0,
            )
        compute_stream.synchronize()
        tail_after = struct.unpack_from("<Q", control.host_view.numpy(), 64)[0]
        assert tail_after == tail_before, (
            "acquire_cookie_group must reject completion slot with bit-63 error sentinel without staging commands"
        )
        assert int(active[2][0].item()) == -1
        assert int(active[3][0].item()) == -1
        dev_comp[next_dem_slot] = 0

        # Sub-case 2: wait_cookie / wait_cookie_group with bit-63 error sentinel and worker_state == STATE_RUNNING.
        s_err = int(state[3][2].item())
        assert s_err >= 0
        off_err = int(vram_slot_byte_off[s_err].item())
        nb_err = rate_list[expert_rates[2]]
        poison = torch.full((nb_err,), 0xCC, dtype=torch.uint8)
        device_pool[off_err : off_err + nb_err].copy_(poison.to(device))
        canon_meta[5][s_err] = 1
        err_cs = 2
        dev_comp[err_cs] = err_io

        state[5][2] = s_err            # inflight_slot[2]
        state[6][2] = 0                # inflight_is_bypass[2]
        state[13][s_err] = 2           # vram_owner[s_err]
        state[16][s_err] = err_cs      # vram_slot_comp[s_err]
        canon_meta[0][s_err] = 1       # vram_slot_n_cmds[s_err]
        canon_meta[2][2] = 1           # inflight_n_cmds[2]

        layer_w13_base[2 * 2 + 0] = 0x77777
        layer_w13_base[2 * 2 + 1] = 0x88888
        layer_w2_base[2] = 0x99999

        active[0].fill_(1)
        active[1][0] = 2
        active[2][0] = s_err
        active[3][0] = err_cs
        active[4][0] = 5  # expected cookie < err_io (unsigned!), must still fail on bit 63
        active[5][0] = 1

        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_wait_and_bind_p8(
                state[0], state[1], state[2],
                state[3], state[4], state[5], state[6], state[9], state[10],
                state[13], state[16], state[18], state[20],
                active[0], active[1], active[2], active[3], active[4],
                vram_slot_byte_off, expert_rate_all, rate_bytes_t,
                layer_w13_base, layer_w2_base,
                0, E,
                canon_meta[0], canon_meta[1], canon_meta[2], canon_meta[3],
                canon_meta[4], canon_meta[5], active[5],
                device_pool, unpack_scratch, state[17], ram_slot_byte_off, state[21],
                C, H, 0,
            )
        compute_stream.synchronize()

        assert int(active[2][0].item()) == -1, "wait_cookie must fail on bit-63 error sentinel"
        assert int(state[5][2].item()) == -1
        assert int(state[3][2].item()) == -1
        assert int(state[13][s_err].item()) == -1
        assert int(canon_meta[5][s_err].item()) == 1
        assert torch.equal(device_pool[off_err : off_err + nb_err].cpu(), poison)
        assert int(layer_w13_base[2 * 2 + 0].item()) == 0x77777
        assert int(layer_w13_base[2 * 2 + 1].item()) == 0x88888
        assert int(layer_w2_base[2].item()) == 0x99999

        # Sub-case 3: slot_group_done in tiered_moe_demand_and_remap must NOT promote an in-flight
        # background prefetch whose completion slot holds bit-63 error sentinel.
        bg_cs = (comp_slots >> 1) + 1
        dev_comp[bg_cs] = err_io
        e_bg = 3
        s_bg = int(state[3][e_bg].item())
        assert s_bg >= 0
        state[3][e_bg] = -1             # vram_slot[e_bg] = not yet resident
        state[5][e_bg] = s_bg           # inflight_slot[e_bg]
        state[6][e_bg] = 0              # inflight_is_bypass[e_bg]
        state[7][e_bg] = bg_cs          # inflight_comp[e_bg]
        state[8][e_bg] = 3              # inflight_cookie[e_bg]
        canon_meta[2][e_bg] = 1         # inflight_n_cmds[e_bg]
        state[16][s_bg] = bg_cs
        state[17][s_bg] = 3
        canon_meta[0][s_bg] = 1

        route_ids_bg = torch.tensor([[e_bg]], dtype=torch.int32, device=device)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_demand_and_remap(
                state[0], state[1], state[2],
                *state[3:],
                route_ids_bg, route_wts, None,
                out_local_ids, out_wts,
                *active[:5],
                0, E, s_active, -1, -1,
                canon_meta[0], canon_meta[1], canon_meta[2], canon_meta[3],
                canon_meta[4], canon_meta[5], active[5],
                C, 0, 0,
                None,
                vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes_t,
                num_rates, 0,
            )
        compute_stream.synchronize()
        # Because slot_group_done returned false on bit 63, expert e_bg was NOT silently promoted to
        # vram_slot[e_bg]; instead it remained in wait_comp_slots pointing at bg_cs so wait_cookie catches it.
        assert int(state[3][e_bg].item()) == -1, (
            "slot_group_done must not promote a faulted prefetch into vram_slot"
        )
        assert int(active[3][0].item()) == bg_cs
    finally:
        worker.stop()
        control.close()


@pytest.mark.parametrize(
    ("activation", "w13_layout", "swiglu_alpha", "swiglu_beta", "swiglu_limit", "csf_resident"),
    [
        ("swigluoai_uninterleave", "w31", 1.702, 1.0, 7.0, False),
        ("swigluoai_uninterleave", "w31", 1.702, 1.0, 7.0, True),
        ("relu2", "w13", None, None, None, False),
        ("relu2", "w13", None, None, None, True),
    ],
)
def test_tiered_moe_cuda_nvfp4_direct_pool_swigluoai_and_relu2_parity(
    activation, w13_layout, swiglu_alpha, swiglu_beta, swiglu_limit, csf_resident,
    tmp_path, kernel_cache_dir, monkeypatch,
):
    """Verify tiered direct-pool NVFP4 decode TC matches dense b12x for SwiGLUOAI and ReLU^2 (native and CSF)."""
    device = torch.device("cuda:0")
    if torch.cuda.get_device_capability(device)[0] < 12:
        pytest.skip("SM120+ required for NVFP4 decode TC direct-pool kernels")

    from b12x.moe import fused_moe as moe
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.components.moe import PreparedRoutedExperts
    from hyperflare_recipes.components.tiered_moe_offload import (
        TieredExpertExtentPacker,
        TieredMoeConfig,
        TieredMoeRuntime,
    )

    L, E, H, I_local, top_k = 1, 16, 512, 256, 4
    w1_rows = I_local if activation == "relu2" else 2 * I_local
    torch.manual_seed(617)

    act_kwargs = {}
    if swiglu_alpha is not None:
        act_kwargs["swiglu_alpha"] = swiglu_alpha
    if swiglu_beta is not None:
        act_kwargs["swiglu_beta"] = swiglu_beta
    if swiglu_limit is not None:
        act_kwargs["swiglu_limit"] = swiglu_limit

    plan = moe.plan_weights(
        source=moe.PackedSource(format="modelopt_nvfp4", w13_layout=w13_layout),
        activation=moe.ActivationSpec(mode="a4", nonlinearity=activation, io_dtype=torch.bfloat16, **act_kwargs),
        geometry=moe.MoEGeometry(num_experts=E, hidden_size=H, intermediate_size=I_local),
        constraints=moe.WeightPlanConstraints(scale_compression="csf" if csf_resident else None),
    )
    scale_scratch = (
        (
            torch.empty((E, w1_rows, H // 16), dtype=torch.float8_e4m3fn, device=device),
            torch.empty((E, H, I_local // 16), dtype=torch.float8_e4m3fn, device=device),
        )
        if csf_resident
        else None
    )
    packed = moe.PackedWeights(
        w13=torch.randint(0, 256, (E, w1_rows, H // 2), dtype=torch.uint8, device=device),
        w2=torch.randint(0, 256, (E, H, I_local // 2), dtype=torch.uint8, device=device),
        w13_block_scales=torch.randint(40, 72, (E, w1_rows, H // 16), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn),
        w2_block_scales=torch.randint(40, 72, (E, H, I_local // 16), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn),
        w13_global_scales=torch.full((E,), 0.02, dtype=torch.float32, device=device),
        w2_global_scales=torch.full((E,), 0.02, dtype=torch.float32, device=device),
        input_scale=torch.full((E,), 1.0, dtype=torch.float32, device=device),
        intermediate_scale=torch.full((E,), 1.0, dtype=torch.float32, device=device),
    )
    ref_experts = moe.prepare_weights(plan=plan, weights=packed, scale_scratch=scale_scratch)

    ext_dir = tmp_path / f"dp_{activation}_{int(csf_resident)}"
    cfg = TieredMoeConfig(
        num_layers=L, num_experts=E, hidden_size=H, intermediate_size=I_local, top_k=top_k,
        extents_dir=ext_dir, predictor_mode="none",
        s_active_decode=E, s_active_prefill=E, max_decode_tokens=4,
    )
    packer = TieredExpertExtentPacker(cfg)
    scales = [packer.load_or_ingest(0, lambda: ref_experts, device=device)]
    packer.finalize()
    routers = (torch.randn((E, H), dtype=torch.bfloat16, device=device) * 0.05,)
    rt = TieredMoeRuntime(
        cfg, packer, router_weights=routers, router_biases=None,
        device=device, kernel_cache=kernel_cache_dir, core_storage=None,
    )
    assert rt.direct_pool_nvfp4 is True
    try:
        slab_bytes = rt.layout.slab_bytes
        seg_raw = [p.read_bytes() for p in rt.seg_paths]
        dir_raw = rt.dir_path.read_bytes()
        disk_slabs = torch.empty((L * E, slab_bytes), dtype=torch.uint8)
        for idx in range(L * E):
            seg_idx, _rsv, off, nb = struct.unpack_from("<IIQQ", dir_raw, idx * 24)
            disk_slabs[idx, :nb].copy_(torch.frombuffer(bytearray(seg_raw[seg_idx][off : off + nb]), dtype=torch.uint8))

        T_dec = 4
        x_dec = torch.randn((T_dec, H), dtype=torch.bfloat16, device=device) * 0.5
        ids_dec = torch.stack(
            [torch.randperm(E, device=device)[:top_k].to(torch.int32) for _ in range(T_dec)],
            dim=0,
        )
        wts_dec = torch.softmax(torch.randn((T_dec, top_k), dtype=torch.float32, device=device), dim=-1)
        out_ref = torch.empty((T_dec, H), dtype=torch.bfloat16, device=device)
        out_off = torch.empty((T_dec, H), dtype=torch.bfloat16, device=device)

        T_pre = 36
        x_pre = torch.randn((T_pre, H), dtype=torch.bfloat16, device=device) * 0.5
        ids_pre = torch.stack(
            [torch.randperm(E, device=device)[:top_k].to(torch.int32) for _ in range(T_pre)],
            dim=0,
        )
        wts_pre = torch.softmax(torch.randn((T_pre, top_k), dtype=torch.float32, device=device), dim=-1)
        out_pre_ref = torch.empty((T_pre, H), dtype=torch.bfloat16, device=device)
        out_pre_off = torch.empty((T_pre, H), dtype=torch.bfloat16, device=device)

        decode_tc_cfg = moe.MoeDecodeConfig(
            backend="micro",
            route_planner="internal",
            max_active_clusters=None,
            dynamic_tile_m=None,
            dynamic_route_mode=None,
            nvfp4_decode_tc=True,
            csf_inline_scales=csf_resident,
        )
        orig_plan_execution = moe.plan_execution

        def _plan_exec_with_decode_tc(*args, **kwargs):
            capacity = kwargs.get("capacity")
            if capacity is not None and getattr(capacity, "max_tokens", 0) <= T_dec:
                return orig_plan_execution(*args, **{**kwargs, "override": decode_tc_cfg})
            return orig_plan_execution(*args, **kwargs)

        monkeypatch.setattr(moe, "plan_execution", _plan_exec_with_decode_tc)
        with RecordedPreparationSession(
            device=device,
            checkpoint=f"nvfp4-dp-{activation}",
            workload_schema="nvfp4-dp-acts",
            numerical_policy="default",
            autotune_effort="off",
        ) as session:
            arena = ScratchArena(device)
            session.register_scratch(arena)
            ref_op = PreparedRoutedExperts(
                x_dec, ref_experts, ids_dec, wts_dec, out_ref,
                session=session, name="ref_dec", workspace=arena,
            ).functional(session=session)
            off_op = PreparedRoutedExperts(
                x_dec, scales[0], ids_dec, wts_dec, out_off,
                session=session, name="off_dec", workspace=arena,
            ).functional(session=session)
            ref_pre_op = PreparedRoutedExperts(
                x_pre, ref_experts, ids_pre, wts_pre, out_pre_ref,
                session=session, name="ref_pre", workspace=arena,
            ).functional(session=session)
            off_pre_op = PreparedRoutedExperts(
                x_pre, scales[0], ids_pre, wts_pre, out_pre_off,
                session=session, name="off_pre", workspace=arena,
            ).functional(session=session)
            session.tune(show_progress=False)
            session.freeze()

            assert off_op._use_direct_pool_decode is True
            assert off_op.staged is None
            assert off_op.plan.component_id == "moe.nvfp4_decode_tc_direct_pool"
            assert off_op.plan.query.activation == activation
            assert off_op.plan.query.csf_inline_scales is csf_resident
            if swiglu_alpha is not None:
                assert off_op.plan.query.swiglu_alpha == swiglu_alpha
                assert off_op.plan.query.swiglu_beta == swiglu_beta
            assert off_pre_op._use_direct_pool_prefill is False
            assert off_pre_op.staged is not None
            if csf_resident:
                assert rt.layout.w1s_shape == (
                    ((w1_rows + 127) // 128) * 128,
                    ((H // 16 + 3) // 4) * 4,
                )

            compute_stream = torch.cuda.Stream(device=device)
            worker = _HostTransferWorker(
                control=rt.control_region,
                device_pool=rt.device_pool[:E],
                device_completions=rt.device_completions,
                disk_slabs=disk_slabs,
                host_pool_bytes=0,
                ring_capacity=cfg.ring_capacity,
                completion_slots=cfg.completion_slots,
                use_device_completions=True,
            )
            worker.start()
            try:
                with torch.cuda.stream(compute_stream):
                    rt.mod.tiered_moe_init(
                        rt.control_tensor, rt.device_completions, rt.dir_meta,
                        rt.layer_weights, rt.priority_order,
                        rt.vram_slot, rt.ram_slot,
                        rt.inflight_slot, rt.inflight_is_bypass, rt.inflight_comp, rt.inflight_cookie,
                        rt.ram_inflight_slot, rt.ram_inflight_comp, rt.ram_inflight_cookie,
                        rt.admit_score,
                        rt.vram_owner, rt.vram_last_use, rt.vram_pin_step, rt.vram_slot_comp, rt.vram_slot_cookie,
                        rt.ram_owner, rt.ram_last_use, rt.ram_slot_comp, rt.ram_slot_cookie,
                        rt.init_status,
                        L, E, slab_bytes, E, 0, E, E,
                    )
                compute_stream.synchronize()
                assert int(rt.init_status.item()) == 0
                with torch.cuda.stream(compute_stream):
                    y_ref = ref_op(x_dec, ids_dec, wts_dec)
                    y_off = off_op(x_dec, ids_dec, wts_dec)
                    y_pre_ref = ref_pre_op(x_pre, ids_pre, wts_pre)
                    y_pre_off = off_pre_op(x_pre, ids_pre, wts_pre)
                compute_stream.synchronize()
                cos = torch.nn.functional.cosine_similarity(
                    y_off.float().flatten(), y_ref.float().flatten(), dim=0
                ).item()
                max_abs = float(y_ref.float().abs().max().item())
                max_diff = float((y_off.float() - y_ref.float()).abs().max().item())
                assert cos > 0.99999, f"{activation} csf={csf_resident} cos={cos}"
                assert max_diff <= max(2e-2, 0.01 * max_abs), (
                    f"{activation} csf={csf_resident} max_diff={max_diff} vs max_abs={max_abs}"
                )
                pre_cos = torch.nn.functional.cosine_similarity(
                    y_pre_off.float().flatten(), y_pre_ref.float().flatten(), dim=0
                ).item()
                pre_max_abs = float(y_pre_ref.float().abs().max().item())
                pre_max_diff = float((y_pre_off.float() - y_pre_ref.float()).abs().max().item())
                assert pre_cos > 0.9999, f"{activation} prefill csf={csf_resident} cos={pre_cos}"
                assert pre_max_diff <= max(5e-2, 0.02 * pre_max_abs), (
                    f"{activation} prefill csf={csf_resident} max_diff={pre_max_diff} vs max_abs={pre_max_abs}"
                )
            finally:
                worker.stop()
    finally:
        rt.close()


@pytest.mark.parametrize("enable_ram_writeback", [0, 1])
def test_trellis_p8_multi_cta_unpack_no_flag_race_cuda(kernel_mod, enable_ram_writeback):
    """Multi-CTA TrellisMX active unpack (scratch_slots=4, K=6) unpacks bit-exact without inter-CTA races.

    Regression test for clearing vram_slot_needs_unpack inside the multi-CTA unpack kernel when
    enable_ram_writeback=0: keeping vram_slot_needs_unpack read-only during unpack and clearing in
    the grid-barriered epilogue guarantees every CTA sees identical flags across K > scratch_slots.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)

    L, E, C, H = 1, 8, 3, 64
    s_active = 8
    k_tiles = H // 16
    atom_r0 = 4096 * 3 * k_tiles
    atom_r1 = 8192 * 3 * k_tiles
    rate_list = [C * atom_r0, C * atom_r1]
    expert_rates = [i % 2 for i in range(E)]
    num_rates = len(rate_list)
    max_slab = max(rate_list)
    gen = torch.Generator().manual_seed(1234 + enable_ram_writeback)

    raw_slabs: list[torch.Tensor] = []
    canonical_expected: list[torch.Tensor] = []
    disk_extents: list[torch.Tensor] = []
    for e in range(E):
        ab = rate_list[expert_rates[e]] // C
        atoms = [torch.randint(1, 255, (ab,), dtype=torch.uint8, generator=gen) for _ in range(C)]
        disk_extents.extend(atoms)
        raw_cat = torch.cat(atoms, dim=0)
        raw_slabs.append(raw_cat)
        canonical_expected.append(_ref_unpack_trellismx_atoms(raw_cat, atoms_per_expert=C, hidden_size=H))

    total_model_bytes = sum(rate_list[r] for r in expert_rates)
    dev_pool_bytes = total_model_bytes + 2 * max_slab
    (
        control,
        device_pool,
        status_out,
        layer_weights,
        priority_order,
        vram_slot_byte_off,
        ram_slot_byte_off,
        state,
        canon_meta,
        active,
    ) = _alloc_varrate_harness(
        device=device,
        L=L,
        E=E,
        num_rates=num_rates,
        device_pool_bytes=dev_pool_bytes,
        s_active=s_active,
    )
    expert_rate_all = torch.tensor(expert_rates, dtype=torch.int32, device=device)
    rate_bytes_t = torch.tensor(rate_list, dtype=torch.int64, device=device)
    # 4 scratch slots with K=6 raw experts exercises multi-CTA concurrency AND K > scratch_slots striding.
    unpack_scratch = torch.zeros((4, max_slab), dtype=torch.uint8, device=device)
    layer_w13_base = torch.zeros((2 * E,), dtype=torch.int64, device=device)
    layer_w2_base = torch.zeros((E,), dtype=torch.int64, device=device)

    worker = _VarRateHostTransferWorker(
        control=control,
        device_pool=device_pool,
        device_completions=state[1],
        disk_extents=disk_extents,
        host_pool_bytes=total_model_bytes,
    )
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init_varrate(
                state[0], state[1], state[2],
                layer_weights, priority_order,
                expert_rate_all, rate_bytes_t,
                vram_slot_byte_off, ram_slot_byte_off,
                *state[3:],
                status_out,
                L, E, num_rates, L * E, L * E, 2, s_active,
                *canon_meta,
                device_pool, unpack_scratch, C, H, 0,
            )
        compute_stream.synchronize()
        worker.wait_idle()
        assert status_out.item() == 0
        state[2][12] = 0

        # Repeat 8 times to stress CTA scheduling order under both enable_ram_writeback=0 and 1.
        target_experts = [0, 1, 2, 3, 4, 5]
        for _ in range(8):
            slots = [int(state[3][e].item()) for e in target_experts]
            assert all(s >= 0 for s in slots)
            for e, s in zip(target_experts, slots, strict=True):
                off = int(vram_slot_byte_off[s].item())
                nb = rate_list[expert_rates[e]]
                device_pool[off : off + nb].copy_(raw_slabs[e].to(device))
                canon_meta[5][s] = 1

            active[0].fill_(len(target_experts))
            active[1][: len(target_experts)] = torch.tensor(target_experts, dtype=torch.int32, device=device)
            active[2][: len(target_experts)] = torch.tensor(slots, dtype=torch.int32, device=device)
            active[3][: len(target_experts)] = -1
            active[4][: len(target_experts)] = 0
            active[5][: len(target_experts)] = 1

            with torch.cuda.stream(compute_stream):
                mod.tiered_moe_wait_and_bind_p8(
                    state[0], state[1], state[2],
                    state[3], state[4], state[5], state[6], state[9], state[10],
                    state[13], state[16], state[18], state[20],
                    active[0], active[1], active[2], active[3], active[4],
                    vram_slot_byte_off, expert_rate_all, rate_bytes_t,
                    layer_w13_base, layer_w2_base,
                    0, E,
                    canon_meta[0], canon_meta[1], canon_meta[2], canon_meta[3],
                    canon_meta[4], canon_meta[5], active[5],
                    device_pool, unpack_scratch, state[17], ram_slot_byte_off, state[21],
                    C, H, enable_ram_writeback,
                )
            compute_stream.synchronize()

            for e, s in zip(target_experts, slots, strict=True):
                off = int(vram_slot_byte_off[s].item())
                nb = rate_list[expert_rates[e]]
                assert int(canon_meta[5][s].item()) == 0, f"slot {s} flag not cleared (wb={enable_ram_writeback})"
                assert torch.equal(device_pool[off : off + nb].cpu(), canonical_expected[e]), (
                    f"expert {e} corrupted/skipped under multi-CTA unpack (wb={enable_ram_writeback})"
                )
    finally:
        worker.stop()


def test_varrate_disjoint_ram_preserves_vram_and_avoids_nvme_thrashing_cuda(kernel_mod):
    """Disjoint variable-rate RAM (`host_pool_bytes < vram_used_bytes`) places 100% of cold experts
    in Host RAM without floor() leakage when `vram + ram >= model`, fills partial slack cleanly,
    never evicts VRAM-only hot experts straight to NVMe on misses or speculative prefetch, and
    preserves 2-tier promotion for any rate sub-bucket with `rr_cap == 0`."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)

    rate_list = [4096, 8192]
    num_rates = len(rate_list)
    max_slab = max(rate_list)

    # Case 1: Full-fit disjoint RAM at the exact IEEE-754 floor() boundary (`L=3, E=16`).
    # Persistent VRAM = 192 KiB (64 KiB/layer -> 11 experts/layer, leaving exact need_l = 32 KiB/layer,
    # rem_bytes_total = 96 KiB). With host_pool_bytes == 96 KiB (< 192 KiB so ram_inclusive=False),
    # proportional floor((32768.0/98304.0)*98304.0) == 32767 < 32768 would strand cold experts on disk
    # without the full-fit fast path.
    L1, E1, s_active1 = 3, 16, 4
    expert_rates1 = [(l + e) % 2 for l in range(L1) for e in range(E1)]
    gen1 = torch.Generator().manual_seed(4242)
    disk_extents1 = [
        torch.randint(1, 255, (rate_list[expert_rates1[idx]],), dtype=torch.uint8, generator=gen1)
        for idx in range(L1 * E1)
    ]
    dev_pool_bytes1 = s_active1 * max_slab + 192 * 1024
    host_pool_bytes1 = 96 * 1024
    (
        control,
        device_pool,
        status_out,
        layer_weights,
        priority_order,
        vram_slot_byte_off,
        ram_slot_byte_off,
        state,
        canon_meta,
        active,
    ) = _alloc_varrate_harness(
        device=device,
        L=L1,
        E=E1,
        num_rates=num_rates,
        device_pool_bytes=dev_pool_bytes1,
        s_active=s_active1,
    )
    expert_rate_all1 = torch.tensor(expert_rates1, dtype=torch.int32, device=device)
    rate_bytes_t = torch.tensor(rate_list, dtype=torch.int64, device=device)
    layer_w13_base1 = torch.zeros((2 * E1,), dtype=torch.int64, device=device)
    layer_w2_base1 = torch.zeros((E1,), dtype=torch.int64, device=device)

    worker = _VarRateHostTransferWorker(
        control=control,
        device_pool=device_pool,
        device_completions=state[1],
        disk_extents=disk_extents1,
        host_pool_bytes=host_pool_bytes1,
    )
    worker.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init_varrate(
                state[0], state[1], state[2],
                layer_weights, priority_order,
                expert_rate_all1, rate_bytes_t,
                vram_slot_byte_off, ram_slot_byte_off,
                *state[3:],
                status_out,
                L1, E1, num_rates, L1 * E1, L1 * E1, s_active1, s_active1,
                *canon_meta,
            )
        compute_stream.synchronize()
        worker.wait_idle()
        assert status_out.item() == 0

        init_vram = state[3].cpu().tolist()
        init_ram = state[4].cpu().tolist()
        vram_only_l0 = [e for e in range(E1) if init_vram[e] >= 0 and init_ram[e] < 0]
        ram_only_l0 = [e for e in range(E1) if init_vram[e] < 0 and init_ram[e] >= 0]
        disk_only = [idx for idx in range(L1 * E1) if init_vram[idx] < 0 and init_ram[idx] < 0]
        assert len(vram_only_l0) >= 8, f"expected >=8 hot VRAM-only experts, got {vram_only_l0}"
        assert len(ram_only_l0) >= 2, f"expected >=2 cold RAM-only experts, got {ram_only_l0}"
        assert disk_only == [], f"all non-VRAM experts must fit in disjoint RAM, left on disk: {disk_only}"
        assert int(state[2][4].item()) > 0
        assert int(state[2][1].item()) == E1 | (1 << 32), "disjoint host tier"

        # Drive 10 consecutive demand misses on cold RAM-only experts so admit_score exceeds
        # ADMIT_THRESHOLD (2). Every miss must stream HOST_TO_DEV -> bypass with ZERO DISK_TO_DEV
        # and ZERO eviction of hot VRAM-only experts.
        cmds_before = len(worker.commands_seen)
        disk_misses_before = int(state[2][15].item())
        hot_probe = vram_only_l0[:2]
        cold_probe = ram_only_l0[:2]
        for step in range(10):
            r_ids = torch.tensor([[cold_probe[0], cold_probe[1]]], dtype=torch.int32, device=device)
            r_wts = torch.tensor([[0.5, 0.5]], dtype=torch.float32, device=device)
            out_ids = torch.full_like(r_ids, -1)
            out_wts = torch.zeros_like(r_wts)
            with torch.cuda.stream(compute_stream):
                mod.tiered_moe_demand_and_remap(
                    *state,
                    r_ids, r_wts, None, out_ids, out_wts, *active[:5],
                    0, E1, s_active1, -1, -1,
                    canon_meta[0], canon_meta[1], canon_meta[2], canon_meta[3],
                    canon_meta[4], canon_meta[5], active[5],
                    0, 0, 0, None,
                    vram_slot_byte_off, ram_slot_byte_off, expert_rate_all1, rate_bytes_t, num_rates, 1,
                )
                mod.tiered_moe_wait_and_bind_p8(
                    state[0], state[1], state[2],
                    state[3], state[4], state[5], state[6], state[9], state[10],
                    state[13], state[16], state[18], state[20],
                    active[0], active[1], active[2], active[3], active[4],
                    vram_slot_byte_off, expert_rate_all1, rate_bytes_t,
                    layer_w13_base1, layer_w2_base1,
                    0, E1,
                    canon_meta[0], canon_meta[1], canon_meta[2], canon_meta[3],
                    canon_meta[4], canon_meta[5], active[5],
                )
            compute_stream.synchronize()
            for e in cold_probe:
                off = int(layer_w13_base1[2 * e].item()) * 4
                nb = rate_list[expert_rates1[e]]
                assert torch.equal(device_pool[off : off + nb].cpu(), disk_extents1[e]), (
                    f"step {step} cold expert {e} bytes mismatch in bypass slot"
                )
        worker.wait_idle()

        new_cmds = worker.commands_seen[cmds_before:]
        assert new_cmds and all(cmd[0] == OPCODE_HOST_TO_DEV for cmd in new_cmds), (
            f"expected only HOST_TO_DEV commands, saw: {[cmd[0] for cmd in new_cmds]}"
        )
        assert int(state[2][15].item()) == disk_misses_before
        after_vram = state[3].cpu().tolist()
        for e in vram_only_l0:
            assert after_vram[e] >= 0, f"hot VRAM-only expert {e} was evicted to NVMe!"

        # Follow up with a step hitting hot VRAM-only experts: must remain 100% VRAM hits (0 transfers).
        cmds_hot = len(worker.commands_seen)
        r_ids = torch.tensor([[hot_probe[0], hot_probe[1]]], dtype=torch.int32, device=device)
        r_wts = torch.tensor([[0.5, 0.5]], dtype=torch.float32, device=device)
        out_ids = torch.full_like(r_ids, -1)
        out_wts = torch.zeros_like(r_wts)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_demand_and_remap(
                *state,
                r_ids, r_wts, None, out_ids, out_wts, *active[:5],
                0, E1, s_active1, -1, -1,
                canon_meta[0], canon_meta[1], canon_meta[2], canon_meta[3],
                canon_meta[4], canon_meta[5], active[5],
                0, 0, 0, None,
                vram_slot_byte_off, ram_slot_byte_off, expert_rate_all1, rate_bytes_t, num_rates, 1,
            )
            mod.tiered_moe_wait_and_bind_p8(
                state[0], state[1], state[2],
                state[3], state[4], state[5], state[6], state[9], state[10],
                state[13], state[16], state[18], state[20],
                active[0], active[1], active[2], active[3], active[4],
                vram_slot_byte_off, expert_rate_all1, rate_bytes_t,
                layer_w13_base1, layer_w2_base1,
                0, E1,
                canon_meta[0], canon_meta[1], canon_meta[2], canon_meta[3],
                canon_meta[4], canon_meta[5], active[5],
            )
        compute_stream.synchronize()
        worker.wait_idle()
        assert len(worker.commands_seen) == cmds_hot
    finally:
        worker.stop()
        control.close()

    # Case 1b: Full-fit disjoint RAM WITH clean-ring headroom (`host_pool_bytes = 176 KiB < 192 KiB`
    # VRAM, `>= 96 KiB + 2 * 36 KiB` clean-ring bytes -> mirrors 60-120 GiB RAM hosts on TP=2).
    # Verify per-(layer, rate) exclusive 2-level DEV_TO_HOST swap:
    # - 100% of experts live in VRAM U RAM (0 disk-only) with empty clean-ring slots in VRAM & RAM;
    # - repeated misses past ADMIT_THRESHOLD promote cold RAM expert into persistent VRAM while
    #   demoting the LRU VRAM victim into an empty RAM slot via OPCODE_DEV_TO_HOST (0 DISK_TO_DEV);
    # - subsequent access to promoted expert is a 0-transfer VRAM hit;
    # - subsequent access to demoted victim reads bit-exact bytes from Host RAM (0 DISK_TO_DEV).
    host_pool_clean1b = 176 * 1024
    (
        control1b,
        device_pool1b,
        status_out1b,
        layer_weights1b,
        priority_order1b,
        vram_slot_byte_off1b,
        ram_slot_byte_off1b,
        state1b,
        canon_meta1b,
        active1b,
    ) = _alloc_varrate_harness(
        device=device,
        L=L1,
        E=E1,
        num_rates=num_rates,
        device_pool_bytes=dev_pool_bytes1,
        s_active=s_active1,
    )
    layer_w13_base1b = torch.zeros((2 * E1,), dtype=torch.int64, device=device)
    layer_w2_base1b = torch.zeros((E1,), dtype=torch.int64, device=device)
    worker1b = _VarRateHostTransferWorker(
        control=control1b,
        device_pool=device_pool1b,
        device_completions=state1b[1],
        disk_extents=disk_extents1,
        host_pool_bytes=host_pool_clean1b,
    )
    worker1b.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init_varrate(
                state1b[0], state1b[1], state1b[2],
                layer_weights1b, priority_order1b,
                expert_rate_all1, rate_bytes_t,
                vram_slot_byte_off1b, ram_slot_byte_off1b,
                *state1b[3:],
                status_out1b,
                L1, E1, num_rates, L1 * E1, L1 * E1, s_active1, s_active1,
                *canon_meta1b,
            )
        compute_stream.synchronize()
        worker1b.wait_idle()
        assert status_out1b.item() == 0

        init_vram1b = state1b[3].cpu().tolist()
        init_ram1b = state1b[4].cpu().tolist()
        vram_only1b = [e for e in range(E1) if init_vram1b[e] >= 0 and init_ram1b[e] < 0]
        ram_only1b = [e for e in range(E1) if init_vram1b[e] < 0 and init_ram1b[e] >= 0]
        assert len(vram_only1b) >= 6 and len(ram_only1b) >= 4
        assert all((init_vram1b[idx] >= 0) ^ (init_ram1b[idx] >= 0) for idx in range(L1 * E1))

        # Pick a rate-1 (8 KiB) cold RAM-only expert and drive 4 steps so admit_score >= ADMIT_THRESHOLD.
        cold_e1b = next((e for e in ram_only1b if expert_rates1[e] == 1), ram_only1b[0])
        cmds_before1b = len(worker1b.commands_seen)
        disk_before1b = int(state1b[2][15].item())
        for _ in range(4):
            r_ids = torch.tensor([[cold_e1b]], dtype=torch.int32, device=device)
            r_wts = torch.tensor([[1.0]], dtype=torch.float32, device=device)
            out_ids = torch.full_like(r_ids, -1)
            out_wts = torch.zeros_like(r_wts)
            with torch.cuda.stream(compute_stream):
                mod.tiered_moe_demand_and_remap(
                    *state1b,
                    r_ids, r_wts, None, out_ids, out_wts, *active1b[:5],
                    0, E1, s_active1, -1, -1,
                    canon_meta1b[0], canon_meta1b[1], canon_meta1b[2], canon_meta1b[3],
                    canon_meta1b[4], canon_meta1b[5], active1b[5],
                    0, 0, 0, None,
                    vram_slot_byte_off1b, ram_slot_byte_off1b, expert_rate_all1, rate_bytes_t, num_rates, 1,
                )
                mod.tiered_moe_wait_and_bind_p8(
                    state1b[0], state1b[1], state1b[2],
                    state1b[3], state1b[4], state1b[5], state1b[6], state1b[9], state1b[10],
                    state1b[13], state1b[16], state1b[18], state1b[20],
                    active1b[0], active1b[1], active1b[2], active1b[3], active1b[4],
                    vram_slot_byte_off1b, expert_rate_all1, rate_bytes_t,
                    layer_w13_base1b, layer_w2_base1b,
                    0, E1,
                    canon_meta1b[0], canon_meta1b[1], canon_meta1b[2], canon_meta1b[3],
                    canon_meta1b[4], canon_meta1b[5], active1b[5],
                )
            compute_stream.synchronize()
        worker1b.wait_idle()

        cmds_swap1b = worker1b.commands_seen[cmds_before1b:]
        opcodes1b = [c[0] for c in cmds_swap1b]
        assert OPCODE_HOST_TO_DEV in opcodes1b and OPCODE_DEV_TO_HOST in opcodes1b, (
            f"expected exclusive H2D + D2H swap, saw opcodes: {opcodes1b}"
        )
        assert OPCODE_DISK_TO_DEV not in opcodes1b and int(state1b[2][15].item()) == disk_before1b
        assert int(state1b[3][cold_e1b].item()) >= 0 and int(state1b[4][cold_e1b].item()) < 0, (
            f"cold expert {cold_e1b} must promote into persistent VRAM"
        )
        # Verify the promoted expert is now a 0-transfer VRAM hit with bit-exact bytes.
        cmds_hit1b = len(worker1b.commands_seen)
        r_ids = torch.tensor([[cold_e1b]], dtype=torch.int32, device=device)
        r_wts = torch.tensor([[1.0]], dtype=torch.float32, device=device)
        out_ids = torch.full_like(r_ids, -1)
        out_wts = torch.zeros_like(r_wts)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_demand_and_remap(
                *state1b,
                r_ids, r_wts, None, out_ids, out_wts, *active1b[:5],
                0, E1, s_active1, -1, -1,
                canon_meta1b[0], canon_meta1b[1], canon_meta1b[2], canon_meta1b[3],
                canon_meta1b[4], canon_meta1b[5], active1b[5],
                0, 0, 0, None,
                vram_slot_byte_off1b, ram_slot_byte_off1b, expert_rate_all1, rate_bytes_t, num_rates, 1,
            )
            mod.tiered_moe_wait_and_bind_p8(
                state1b[0], state1b[1], state1b[2],
                state1b[3], state1b[4], state1b[5], state1b[6], state1b[9], state1b[10],
                state1b[13], state1b[16], state1b[18], state1b[20],
                active1b[0], active1b[1], active1b[2], active1b[3], active1b[4],
                vram_slot_byte_off1b, expert_rate_all1, rate_bytes_t,
                layer_w13_base1b, layer_w2_base1b,
                0, E1,
                canon_meta1b[0], canon_meta1b[1], canon_meta1b[2], canon_meta1b[3],
                canon_meta1b[4], canon_meta1b[5], active1b[5],
            )
        compute_stream.synchronize()
        worker1b.wait_idle()
        assert len(worker1b.commands_seen) == cmds_hit1b
        off_c = int(layer_w13_base1b[2 * cold_e1b].item()) * 4
        nb_c = rate_list[expert_rates1[cold_e1b]]
        assert torch.equal(device_pool1b[off_c : off_c + nb_c].cpu(), disk_extents1[cold_e1b])

        # Find the demoted LRU VRAM victim and verify it landed in Host RAM (0 NVMe) with bit-exact bytes!
        after_vram1b = state1b[3].cpu().tolist()
        demoted = [e for e in vram_only1b if after_vram1b[e] < 0]
        assert len(demoted) == 1, f"expected exactly 1 demoted VRAM victim, got {demoted}"
        vic_e1b = demoted[0]
        cmds_vic1b = len(worker1b.commands_seen)
        r_ids = torch.tensor([[vic_e1b]], dtype=torch.int32, device=device)
        r_wts = torch.tensor([[1.0]], dtype=torch.float32, device=device)
        out_ids = torch.full_like(r_ids, -1)
        out_wts = torch.zeros_like(r_wts)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_demand_and_remap(
                *state1b,
                r_ids, r_wts, None, out_ids, out_wts, *active1b[:5],
                0, E1, s_active1, -1, -1,
                canon_meta1b[0], canon_meta1b[1], canon_meta1b[2], canon_meta1b[3],
                canon_meta1b[4], canon_meta1b[5], active1b[5],
                0, 0, 0, None,
                vram_slot_byte_off1b, ram_slot_byte_off1b, expert_rate_all1, rate_bytes_t, num_rates, 1,
            )
            mod.tiered_moe_wait_and_bind_p8(
                state1b[0], state1b[1], state1b[2],
                state1b[3], state1b[4], state1b[5], state1b[6], state1b[9], state1b[10],
                state1b[13], state1b[16], state1b[18], state1b[20],
                active1b[0], active1b[1], active1b[2], active1b[3], active1b[4],
                vram_slot_byte_off1b, expert_rate_all1, rate_bytes_t,
                layer_w13_base1b, layer_w2_base1b,
                0, E1,
                canon_meta1b[0], canon_meta1b[1], canon_meta1b[2], canon_meta1b[3],
                canon_meta1b[4], canon_meta1b[5], active1b[5],
            )
        compute_stream.synchronize()
        worker1b.wait_idle()
        vic_cmds = worker1b.commands_seen[cmds_vic1b:]
        assert vic_cmds and all(c[0] == OPCODE_HOST_TO_DEV for c in vic_cmds), (
            f"demoted victim {vic_e1b} must be served from Host RAM (0 NVMe), saw {vic_cmds}"
        )
        off_v = int(layer_w13_base1b[2 * vic_e1b].item()) * 4
        nb_v = rate_list[expert_rates1[vic_e1b]]
        assert torch.equal(device_pool1b[off_v : off_v + nb_v].cpu(), disk_extents1[vic_e1b])
    finally:
        worker1b.stop()
        control1b.close()

    # Case 2: Partial disjoint RAM (`L=2, E=16`, 128 KiB VRAM + 44 KiB RAM = 172 KiB < 192 KiB).
    # Proportional budget_l = 22 KiB packs only 20 KiB/layer (40 KiB total), leaving 4 KiB >= min_disk_rate
    # stranded unless the greedy slack pass runs. Also verify RAM-backed cold misses stream through bypass
    # without evicting VRAM-only hot experts.
    L2, E2, s_active2 = 2, 16, 4
    expert_rates2 = [(l + e) % 2 for l in range(L2) for e in range(E2)]
    gen2 = torch.Generator().manual_seed(4243)
    disk_extents2 = [
        torch.randint(1, 255, (rate_list[expert_rates2[idx]],), dtype=torch.uint8, generator=gen2)
        for idx in range(L2 * E2)
    ]
    dev_pool_bytes2 = s_active2 * max_slab + 128 * 1024
    host_pool_partial = 44 * 1024
    (
        control2,
        device_pool2,
        status_out2,
        layer_weights2,
        priority_order2,
        vram_slot_byte_off2,
        ram_slot_byte_off2,
        state2,
        canon_meta2,
        active2,
    ) = _alloc_varrate_harness(
        device=device,
        L=L2,
        E=E2,
        num_rates=num_rates,
        device_pool_bytes=dev_pool_bytes2,
        s_active=s_active2,
    )
    expert_rate_all2 = torch.tensor(expert_rates2, dtype=torch.int32, device=device)
    layer_w13_base2 = torch.zeros((2 * E2,), dtype=torch.int64, device=device)
    layer_w2_base2 = torch.zeros((E2,), dtype=torch.int64, device=device)
    worker2 = _VarRateHostTransferWorker(
        control=control2,
        device_pool=device_pool2,
        device_completions=state2[1],
        disk_extents=disk_extents2,
        host_pool_bytes=host_pool_partial,
    )
    worker2.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init_varrate(
                state2[0], state2[1], state2[2],
                layer_weights2, priority_order2,
                expert_rate_all2, rate_bytes_t,
                vram_slot_byte_off2, ram_slot_byte_off2,
                *state2[3:],
                status_out2,
                L2, E2, num_rates, L2 * E2, L2 * E2, s_active2, s_active2,
                *canon_meta2,
            )
        compute_stream.synchronize()
        worker2.wait_idle()
        assert status_out2.item() == 0

        vram2 = state2[3].cpu().tolist()
        ram2 = state2[4].cpu().tolist()
        ram_bytes_used = sum(rate_list[expert_rates2[idx]] for idx in range(L2 * E2) if ram2[idx] >= 0)
        min_disk_rate = min(
            rate_list[expert_rates2[idx]] for idx in range(L2 * E2) if vram2[idx] < 0 and ram2[idx] < 0
        )
        assert ram_bytes_used == host_pool_partial, (
            f"slack-fill must pack all 44 KiB (pre-PR packed 40 KiB), got {ram_bytes_used}"
        )
        assert host_pool_partial - ram_bytes_used < min_disk_rate
        assert all(not (vram2[idx] >= 0 and ram2[idx] >= 0) for idx in range(L2 * E2))

        vram_only2 = [e for e in range(E2) if vram2[e] >= 0 and ram2[e] < 0]
        ram_only2 = [e for e in range(E2) if vram2[e] < 0 and ram2[e] >= 0]
        assert ram_only2
        cmds2 = len(worker2.commands_seen)
        for _ in range(5):
            r_ids = torch.tensor([[ram_only2[0]]], dtype=torch.int32, device=device)
            r_wts = torch.tensor([[1.0]], dtype=torch.float32, device=device)
            out_ids = torch.full_like(r_ids, -1)
            out_wts = torch.zeros_like(r_wts)
            with torch.cuda.stream(compute_stream):
                mod.tiered_moe_demand_and_remap(
                    *state2,
                    r_ids, r_wts, None, out_ids, out_wts, *active2[:5],
                    0, E2, s_active2, -1, -1,
                    canon_meta2[0], canon_meta2[1], canon_meta2[2], canon_meta2[3],
                    canon_meta2[4], canon_meta2[5], active2[5],
                    0, 0, 0, None,
                    vram_slot_byte_off2, ram_slot_byte_off2, expert_rate_all2, rate_bytes_t, num_rates, 1,
                )
                mod.tiered_moe_wait_and_bind_p8(
                    state2[0], state2[1], state2[2],
                    state2[3], state2[4], state2[5], state2[6], state2[9], state2[10],
                    state2[13], state2[16], state2[18], state2[20],
                    active2[0], active2[1], active2[2], active2[3], active2[4],
                    vram_slot_byte_off2, expert_rate_all2, rate_bytes_t,
                    layer_w13_base2, layer_w2_base2,
                    0, E2,
                    canon_meta2[0], canon_meta2[1], canon_meta2[2], canon_meta2[3],
                    canon_meta2[4], canon_meta2[5], active2[5],
                )
            compute_stream.synchronize()
        worker2.wait_idle()
        cmds2_seen = [cmd[0] for cmd in worker2.commands_seen[cmds2:]]
        assert cmds2_seen and all(op in (OPCODE_HOST_TO_DEV, OPCODE_DEV_TO_HOST) for op in cmds2_seen), (
            f"partial disjoint RAM miss must never hit NVMe, saw opcodes: {cmds2_seen}"
        )
        vram2_after = state2[3].cpu().tolist()
        ram2_after = state2[4].cpu().tolist()
        ram_inf2_after = state2[9].cpu().tolist()
        assert vram2_after[ram_only2[0]] >= 0, (
            f"repeated partial disjoint miss on {ram_only2[0]} should promote into VRAM via DEV_TO_HOST"
        )
        for e in vram_only2:
            assert vram2_after[e] >= 0 or ram2_after[e] >= 0 or ram_inf2_after[e] >= 0, (
                f"partial disjoint miss dropped VRAM-only expert {e} straight to NVMe!"
            )
    finally:
        worker2.stop()
        control2.close()

    # Case 3: Per-rate RAM emptiness (`rr_cap == 0` for rate 1 while rate 0 has `rr_cap > 0`).
    # Verify `can_evict_vram` checks per-rate `rr_cap == 0` so a hot disk-only rate-1 expert
    # can still promote into its rate-1 VRAM sub-bucket instead of hitting NVMe every step.
    L3, E3, s_active3 = 1, 10, 2
    # Total model = 5*4K + 5*8K = 60 KiB (> 48 KiB dev_pool -> not full_resident).
    # Persistent VRAM = 32 KiB packs e0..e5 (e0..e3 rate 0, e4..e5 rate 1).
    # Cold experts: e6 (rate 0, 4 KiB) + e7..e9 (rate 1, 8 KiB each).
    # With 4 KiB host RAM, only e6 fits in RAM -> rate 0 has rr_cap=1, rate 1 has rr_cap=0 and e7 is disk-only.
    expert_rates3 = [0, 0, 0, 0, 1, 1, 0, 1, 1, 1]
    gen3 = torch.Generator().manual_seed(4244)
    disk_extents3 = [
        torch.randint(1, 255, (rate_list[expert_rates3[idx]],), dtype=torch.uint8, generator=gen3)
        for idx in range(L3 * E3)
    ]
    dev_pool_bytes3 = s_active3 * max_slab + 32 * 1024
    host_pool_bytes3 = 4 * 1024
    (
        control3,
        device_pool3,
        status_out3,
        layer_weights3,
        priority_order3,
        vram_slot_byte_off3,
        ram_slot_byte_off3,
        state3,
        canon_meta3,
        active3,
    ) = _alloc_varrate_harness(
        device=device,
        L=L3,
        E=E3,
        num_rates=num_rates,
        device_pool_bytes=dev_pool_bytes3,
        s_active=s_active3,
    )
    expert_rate_all3 = torch.tensor(expert_rates3, dtype=torch.int32, device=device)
    layer_w13_base3 = torch.zeros((2 * E3,), dtype=torch.int64, device=device)
    layer_w2_base3 = torch.zeros((E3,), dtype=torch.int64, device=device)
    worker3 = _VarRateHostTransferWorker(
        control=control3,
        device_pool=device_pool3,
        device_completions=state3[1],
        disk_extents=disk_extents3,
        host_pool_bytes=host_pool_bytes3,
    )
    worker3.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init_varrate(
                state3[0], state3[1], state3[2],
                layer_weights3, priority_order3,
                expert_rate_all3, rate_bytes_t,
                vram_slot_byte_off3, ram_slot_byte_off3,
                *state3[3:],
                status_out3,
                L3, E3, num_rates, L3 * E3, L3 * E3, s_active3, s_active3,
                *canon_meta3,
            )
        compute_stream.synchronize()
        worker3.wait_idle()
        assert status_out3.item() == 0
        # Confirm e6 is in RAM (rate 0 rr_cap=1) while e7 is disk-only (rate 1 rr_cap=0).
        assert int(state3[4][6].item()) >= 0
        assert int(state3[3][7].item()) < 0 and int(state3[4][7].item()) < 0

        for _ in range(4):
            r_ids = torch.tensor([[7]], dtype=torch.int32, device=device)
            r_wts = torch.tensor([[1.0]], dtype=torch.float32, device=device)
            out_ids = torch.full_like(r_ids, -1)
            out_wts = torch.zeros_like(r_wts)
            with torch.cuda.stream(compute_stream):
                mod.tiered_moe_demand_and_remap(
                    *state3,
                    r_ids, r_wts, None, out_ids, out_wts, *active3[:5],
                    0, E3, s_active3, -1, -1,
                    canon_meta3[0], canon_meta3[1], canon_meta3[2], canon_meta3[3],
                    canon_meta3[4], canon_meta3[5], active3[5],
                    0, 0, 0, None,
                    vram_slot_byte_off3, ram_slot_byte_off3, expert_rate_all3, rate_bytes_t, num_rates, 1,
                )
                mod.tiered_moe_wait_and_bind_p8(
                    state3[0], state3[1], state3[2],
                    state3[3], state3[4], state3[5], state3[6], state3[9], state3[10],
                    state3[13], state3[16], state3[18], state3[20],
                    active3[0], active3[1], active3[2], active3[3], active3[4],
                    vram_slot_byte_off3, expert_rate_all3, rate_bytes_t,
                    layer_w13_base3, layer_w2_base3,
                    0, E3,
                    canon_meta3[0], canon_meta3[1], canon_meta3[2], canon_meta3[3],
                    canon_meta3[4], canon_meta3[5], active3[5],
                )
            compute_stream.synchronize()
        worker3.wait_idle()
        assert int(state3[3][7].item()) >= 0, (
            "rate-1 disk-only expert with rr_cap==0 must promote into rate-1 VRAM bucket"
        )
    finally:
        worker3.stop()
        control3.close()

    # Case 4: Speculative prefetch (`tiered_moe_direct_prefetch`) on disjoint varrate pool.
    # Sub-case 4a (`bypass_cap >= 64`, tight full-fit): routes through `use_bypass_prefetch` with exact
    # varrate offsets/sizes, zero hot VRAM evictions, and zero-transfer bit-exact demand hit.
    # Sub-case 4b (`bypass_cap < 64`): `sc = UINT64_MAX` fallback skips eviction (0 transfers, 0 evictions).
    # Sub-case 4c (`bypass_cap >= 64`, clean-ring headroom): `excl_d2h_mode` directly promotes predicted
    # cold RAM expert into persistent VRAM via H2D + D2H swap with 0 DISK_TO_DEV and bit-exact bytes.
    H_pref = 16
    for s_active_p, host_pool_p, expect_mode in (
        (64, 576 * 1024, "bypass"),
        (4, 576 * 1024, "skip"),
        (64, 832 * 1024, "direct_d2h"),
    ):
        Lp, Ep = 4, 64
        expert_rates_p = [(l + e) % 2 for l in range(Lp) for e in range(Ep)]
        gen_p = torch.Generator().manual_seed(4245 + s_active_p + (host_pool_p // 1024))
        disk_extents_p = [
            torch.randint(1, 255, (rate_list[expert_rates_p[idx]],), dtype=torch.uint8, generator=gen_p)
            for idx in range(Lp * Ep)
        ]
        # Total model = 256 experts = 128*4K + 128*8K = 1536 KiB (> dev_pool_p even at s_active_p=64).
        # Reserve s_active_p*8K bypass + 960 KiB persistent VRAM (240 KiB/layer -> 40 experts/layer)
        # + disjoint Host RAM (< 960 KiB): 576 KiB exact-fit, or 832 KiB with clean-ring swap headroom.
        dev_pool_p = s_active_p * max_slab + 960 * 1024
        (
            control_p,
            device_pool_p,
            status_out_p,
            layer_weights_p,
            priority_order_p,
            vram_slot_byte_off_p,
            ram_slot_byte_off_p,
            state_p,
            canon_meta_p,
            active_p,
        ) = _alloc_varrate_harness(
            device=device,
            L=Lp,
            E=Ep,
            num_rates=num_rates,
            device_pool_bytes=dev_pool_p,
            s_active=s_active_p,
            ring_capacity=256,
            completion_slots=1024,
        )
        # Expand slot-indexed arrays when persistent + bypass > L * E (needed for s_active_p=64).
        max_vslots_p = Lp * Ep + s_active_p
        vram_slot_byte_off_p = torch.zeros((max_vslots_p,), dtype=torch.int64, device=device)
        for s_idx, fill_val, dt in (
            (13, -1, torch.int32),
            (14, 0, torch.int64),
            (15, 0, torch.int64),
            (16, -1, torch.int32),
            (17, 0, torch.int64),
        ):
            state_p[s_idx] = torch.full((max_vslots_p,), fill_val, dtype=dt, device=device)
        canon_meta_p = (
            torch.zeros((max_vslots_p,), dtype=torch.uint8, device=device),
            canon_meta_p[1],
            canon_meta_p[2],
            canon_meta_p[3],
            canon_meta_p[4],
            torch.zeros((max_vslots_p,), dtype=torch.uint8, device=device),
        )
        expert_rate_all_p = torch.tensor(expert_rates_p, dtype=torch.int32, device=device)
        layer_w13_base_p = torch.zeros((2 * Ep,), dtype=torch.int64, device=device)
        layer_w2_base_p = torch.zeros((Ep,), dtype=torch.int64, device=device)
        worker_p = _VarRateHostTransferWorker(
            control=control_p,
            device_pool=device_pool_p,
            device_completions=state_p[1],
            disk_extents=disk_extents_p,
            host_pool_bytes=host_pool_p,
        )
        worker_p.start()
        try:
            with torch.cuda.stream(compute_stream):
                mod.tiered_moe_init_varrate(
                    state_p[0], state_p[1], state_p[2],
                    layer_weights_p, priority_order_p,
                    expert_rate_all_p, rate_bytes_t,
                    vram_slot_byte_off_p, ram_slot_byte_off_p,
                    *state_p[3:],
                    status_out_p,
                    Lp, Ep, num_rates, max_vslots_p, Lp * Ep, s_active_p, s_active_p,
                    *canon_meta_p,
                )
            compute_stream.synchronize()
            worker_p.wait_idle()
            assert status_out_p.item() == 0

            vram_p = state_p[3].cpu().tolist()
            ram_p = state_p[4].cpu().tolist()
            vram_only_l1 = [e for e in range(Ep) if vram_p[Ep + e] >= 0 and ram_p[Ep + e] < 0]
            ram_only_l1 = [e for e in range(Ep) if vram_p[Ep + e] < 0 and ram_p[Ep + e] >= 0]
            assert vram_only_l1 and ram_only_l1
            # Pick a rate-1 (8 KiB) RAM-only cold expert on layer 1 so exact varrate size/offset is exercised.
            target_e = next((e for e in ram_only_l1 if expert_rates_p[Ep + e] == 1), ram_only_l1[0])
            target_idx = Ep + target_e

            h_in = torch.ones((1, H_pref), dtype=torch.bfloat16, device=device)
            nv = torch.tensor([1], dtype=torch.int32, device=device)
            logits_scratch = torch.zeros((2 * 8 * Ep,), dtype=torch.float32, device=device)
            w_router = torch.full((Ep, H_pref), -2.0, dtype=torch.bfloat16, device=device)
            w_router[target_e, :] = 10.0

            cmds_before_p = len(worker_p.commands_seen)
            with torch.cuda.stream(compute_stream):
                mod.tiered_moe_direct_prefetch(
                    *state_p,
                    h_in, nv, logits_scratch,
                    w_router, None, 1, 2,
                    None, None, -1, 0,
                    2, 0, 48,
                    canon_meta_p[0], canon_meta_p[1], canon_meta_p[2], canon_meta_p[3],
                    canon_meta_p[4], canon_meta_p[5],
                    0, 0, 0, None,
                    vram_slot_byte_off_p, ram_slot_byte_off_p, expert_rate_all_p, rate_bytes_t, num_rates,
                )
            compute_stream.synchronize()
            worker_p.wait_idle()

            pref_cmds = worker_p.commands_seen[cmds_before_p:]
            vram_p_after = state_p[3].cpu().tolist()
            ram_p_after = state_p[4].cpu().tolist()
            ram_inf_p_after = state_p[9].cpu().tolist()
            if expect_mode == "direct_d2h":
                bypass_base_p = int(state_p[2][5].item())
                assert any(cmd[0] == OPCODE_HOST_TO_DEV and cmd[1] == target_idx for cmd in pref_cmds), (
                    f"expected direct HOST_TO_DEV prefetch for idx={target_idx}, saw {pref_cmds}"
                )
                assert any(cmd[0] == OPCODE_DEV_TO_HOST for cmd in pref_cmds), (
                    f"expected paired DEV_TO_HOST demotion in direct_d2h prefetch, saw {pref_cmds}"
                )
                assert all(cmd[0] != OPCODE_DISK_TO_DEV for cmd in pref_cmds)
                assert 0 <= int(state_p[5][target_idx].item()) < bypass_base_p
                assert int(state_p[6][target_idx].item()) == 0
                for e in vram_only_l1:
                    assert (
                        vram_p_after[Ep + e] >= 0
                        or ram_p_after[Ep + e] >= 0
                        or ram_inf_p_after[Ep + e] >= 0
                    ), f"direct_d2h prefetch dropped VRAM-only expert {e} to NVMe!"
            else:
                for e in vram_only_l1:
                    assert vram_p_after[Ep + e] >= 0, (
                        f"speculative prefetch (mode={expect_mode}) evicted VRAM-only expert {e}"
                    )
            if expect_mode in ("bypass", "direct_d2h"):
                bypass_base_p = int(state_p[2][5].item())
                if expect_mode == "bypass":
                    assert any(cmd[0] == OPCODE_HOST_TO_DEV and cmd[1] == target_idx for cmd in pref_cmds), (
                        f"expected bypass HOST_TO_DEV prefetch for idx={target_idx}, saw {pref_cmds}"
                    )
                    assert int(state_p[5][target_idx].item()) >= bypass_base_p
                    assert int(state_p[6][target_idx].item()) == 1

                # Demand step for the prefetched expert must hit with 0 new transfers
                # and bind bit-exact varrate bytes.
                cmds_dem_p = len(worker_p.commands_seen)
                r_ids = torch.tensor([[target_e]], dtype=torch.int32, device=device)
                r_wts = torch.tensor([[1.0]], dtype=torch.float32, device=device)
                out_ids = torch.full_like(r_ids, -1)
                out_wts = torch.zeros_like(r_wts)
                with torch.cuda.stream(compute_stream):
                    mod.tiered_moe_demand_and_remap(
                        *state_p,
                        r_ids, r_wts, None, out_ids, out_wts, *active_p[:5],
                        1, Ep, s_active_p, -1, -1,
                        canon_meta_p[0], canon_meta_p[1], canon_meta_p[2], canon_meta_p[3],
                        canon_meta_p[4], canon_meta_p[5], active_p[5],
                        0, 0, 0, None,
                        vram_slot_byte_off_p, ram_slot_byte_off_p, expert_rate_all_p, rate_bytes_t, num_rates, 1,
                    )
                    mod.tiered_moe_wait_and_bind_p8(
                        state_p[0], state_p[1], state_p[2],
                        state_p[3], state_p[4], state_p[5], state_p[6], state_p[9], state_p[10],
                        state_p[13], state_p[16], state_p[18], state_p[20],
                        active_p[0], active_p[1], active_p[2], active_p[3], active_p[4],
                        vram_slot_byte_off_p, expert_rate_all_p, rate_bytes_t,
                        layer_w13_base_p, layer_w2_base_p,
                        1, Ep,
                        canon_meta_p[0], canon_meta_p[1], canon_meta_p[2], canon_meta_p[3],
                        canon_meta_p[4], canon_meta_p[5], active_p[5],
                    )
                compute_stream.synchronize()
                worker_p.wait_idle()
                assert len(worker_p.commands_seen) == cmds_dem_p, (
                    f"completed varrate {expect_mode} prefetch must satisfy demand with zero new transfers"
                )
                if expect_mode == "direct_d2h":
                    assert int(state_p[3][target_idx].item()) >= 0
                off_p = int(layer_w13_base_p[2 * target_e].item()) * 4
                nb_p = rate_list[expert_rates_p[target_idx]]
                assert torch.equal(device_pool_p[off_p : off_p + nb_p].cpu(), disk_extents_p[target_idx])
            else:
                assert pref_cmds == [], (
                    f"non-bypass fallback (bypass_cap<64) must skip VRAM-only eviction, saw {pref_cmds}"
                )
        finally:
            worker_p.stop()
            control_p.close()

    # Case 5: Inclusive partial variable-rate pool where s_vcap + s_rcap >= E while s_rcap < E
    # (so E - s_rcap experts remain disk-only). Predictor NVMe->RAM lookahead (do_nvme_to_ram)
    # must NOT early-exit via `no_nvme` and must submit DISK_TO_HOST for a disk-only target.
    L5, E5, s_active5 = 4, 64, 4
    expert_rates5 = [(layer_i + e) % 2 for layer_i in range(L5) for e in range(E5)]
    gen5 = torch.Generator().manual_seed(4251)
    disk_extents5 = [
        torch.randint(1, 255, (rate_list[expert_rates5[idx]],), dtype=torch.uint8, generator=gen5)
        for idx in range(L5 * E5)
    ]
    dev_pool5 = s_active5 * max_slab + 672 * 1024  # 168 KiB/layer -> 28 VRAM experts/layer
    # 40 host slots mirror all 28 device experts. Even after subtracting the
    # fixed-size clean ring, 25 + 40 looks full, but 24 experts are disk-only.
    host_pool5 = 960 * 1024
    (
        control5, device_pool5, status_out5, layer_weights5, priority_order5,
        vram_slot_byte_off5, ram_slot_byte_off5, state5, canon_meta5, _active5,
    ) = _alloc_varrate_harness(
        device=device, L=L5, E=E5, num_rates=num_rates,
        device_pool_bytes=dev_pool5, s_active=s_active5, ring_capacity=256, completion_slots=1024,
    )
    expert_rate_all5 = torch.tensor(expert_rates5, dtype=torch.int32, device=device)
    worker5 = _VarRateHostTransferWorker(
        control=control5, device_pool=device_pool5, device_completions=state5[1],
        disk_extents=disk_extents5, host_pool_bytes=host_pool5,
    )
    worker5.start()
    try:
        compute_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init_varrate(
                state5[0], state5[1], state5[2],
                layer_weights5, priority_order5,
                expert_rate_all5, rate_bytes_t,
                vram_slot_byte_off5, ram_slot_byte_off5,
                *state5[3:], status_out5,
                L5, E5, num_rates, L5 * E5, L5 * E5, s_active5, s_active5,
                *canon_meta5,
            )
        compute_stream.synchronize()
        worker5.wait_idle()
        assert status_out5.item() == 0

        vcap5_l1 = int(state5[2][16 + 4 * 1 + 1].item())
        rcap5_l1 = int(state5[2][16 + 4 * 1 + 3].item())
        assert (vcap5_l1, rcap5_l1) == (28, 40)
        vram5 = state5[3].cpu().tolist()
        ram5 = state5[4].cpu().tolist()
        disk_only5 = [e for e in range(E5) if vram5[E5 + e] < 0 and ram5[E5 + e] < 0]
        assert len(disk_only5) == 24
        target5, stale5 = disk_only5[:2]
        target5_idx = E5 + target5

        h_in5 = torch.ones((1, H_pref), dtype=torch.bfloat16, device=device)
        nv5 = torch.tensor([1], dtype=torch.int32, device=device)
        logits5 = torch.zeros((2 * 8 * E5,), dtype=torch.float32, device=device)
        w_router5 = torch.full((E5, H_pref), -2.0, dtype=torch.bfloat16, device=device)
        w_router5[target5, :] = 10.0
        # A skipped score kernel would send the previous winner to the transfer ring.
        logits5[8 * E5 + stale5] = 10000.0

        cmds_before5 = len(worker5.commands_seen)
        compute_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_direct_prefetch(
                *state5,
                h_in5, nv5, logits5,
                w_router5, None, -1, 0,
                w_router5, None, 1, 2,
                2, 0, 48,
                canon_meta5[0], canon_meta5[1], canon_meta5[2], canon_meta5[3],
                canon_meta5[4], canon_meta5[5],
                0, 0, 0, None,
                vram_slot_byte_off5, ram_slot_byte_off5, expert_rate_all5, rate_bytes_t, num_rates,
            )
        compute_stream.synchronize()
        worker5.wait_idle()
        nvme_cmds5 = worker5.commands_seen[cmds_before5:]
        assert logits5[8 * E5 : 9 * E5].argmax().item() == target5
        assert [cmd[1] for cmd in nvme_cmds5 if cmd[0] == OPCODE_DISK_TO_HOST] == [target5_idx]

        # Case 5b: Inclusive partial varrate pool (`ram_inclusive == true`, `s_rcap < E`) must
        # NOT invert LRU, ossify VRAM slots, or force bypass-only prefetch after RAM LRU evicts
        # a VRAM expert. First verify normal LRU order when a cold VRAM expert has `ram_slot < 0`
        # while a hotter VRAM expert still has `ram_slot >= 0`; then evict EVERY VRAM expert from
        # RAM and verify both demand promotion and speculative prefetch (`bypass_cap>=64`) still
        # promote RAM-only experts into persistent VRAM (`vram_slot >= 0`).
        vram5_res = [e for e in range(E5) if vram5[E5 + e] >= 0]
        ram5_only = [e for e in range(E5) if vram5[E5 + e] < 0 and ram5[E5 + e] >= 0]
        assert len(vram5_res) >= 2 and len(ram5_only) >= 3
        target_rate5 = expert_rates5[E5 + ram5_only[0]]
        same_rate_vram5 = [e for e in vram5_res if expert_rates5[E5 + e] == target_rate5]
        same_rate_ram5 = [e for e in ram5_only if expert_rates5[E5 + e] == target_rate5]
        assert len(same_rate_vram5) >= 2 and len(same_rate_ram5) >= 3
        cold_e5 = same_rate_vram5[0]
        hot_e5 = same_rate_vram5[1]
        for e in same_rate_vram5:
            vs = int(state5[3][E5 + e].item())
            state5[14][vs] = 100  # hot vram_last_use
        state5[14][int(state5[3][E5 + cold_e5].item())] = 1  # strictly coldest LRU victim
        rs_cold = int(state5[4][E5 + cold_e5].item())
        if rs_cold >= 0:
            state5[18][rs_cold] = -1  # ram_owner[rs_cold] = -1
            state5[4][E5 + cold_e5] = -1
        lru_promo5 = same_rate_ram5[0]
        state5[12][E5 + lru_promo5] = 4
        layer_w13_base5 = torch.zeros((2 * E5,), dtype=torch.int64, device=device)
        layer_w2_base5 = torch.zeros((E5,), dtype=torch.int64, device=device)
        r_ids5 = torch.tensor([[lru_promo5]], dtype=torch.int32, device=device)
        r_wts5 = torch.tensor([[1.0]], dtype=torch.float32, device=device)
        out_ids5 = torch.full_like(r_ids5, -1)
        out_wts5 = torch.zeros_like(r_wts5)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_demand_and_remap(
                *state5,
                r_ids5, r_wts5, None, out_ids5, out_wts5, *_active5[:5],
                1, E5, s_active5, -1, -1,
                canon_meta5[0], canon_meta5[1], canon_meta5[2], canon_meta5[3],
                canon_meta5[4], canon_meta5[5], _active5[5],
                0, 0, 0, None,
                vram_slot_byte_off5, ram_slot_byte_off5, expert_rate_all5, rate_bytes_t, num_rates, 1,
            )
            mod.tiered_moe_wait_and_bind_p8(
                state5[0], state5[1], state5[2],
                state5[3], state5[4], state5[5], state5[6], state5[9], state5[10],
                state5[13], state5[16], state5[18], state5[20],
                _active5[0], _active5[1], _active5[2], _active5[3], _active5[4],
                vram_slot_byte_off5, expert_rate_all5, rate_bytes_t,
                layer_w13_base5, layer_w2_base5,
                1, E5,
                canon_meta5[0], canon_meta5[1], canon_meta5[2], canon_meta5[3],
                canon_meta5[4], canon_meta5[5], _active5[5],
            )
        compute_stream.synchronize()
        worker5.wait_idle()
        assert int(state5[3][E5 + lru_promo5].item()) >= 0
        assert int(state5[3][E5 + cold_e5].item()) < 0 and int(state5[3][E5 + hot_e5].item()) >= 0, (
            "inclusive partial varrate LRU must evict cold ram_slot<0 expert before hotter ram_slot>=0 expert"
        )

        # Now evict ALL VRAM-resident experts in layer 1 from RAM (`ram_slot < 0`) so every
        # VRAM slot is VRAM-only, then verify demand promotion and prefetch (`bypass_cap>=64`).
        for e in range(E5):
            if int(state5[3][E5 + e].item()) >= 0:
                rs = int(state5[4][E5 + e].item())
                if rs >= 0:
                    state5[18][rs] = -1  # ram_owner[rs] = -1
                    state5[4][E5 + e] = -1
        promo5_e = same_rate_ram5[1]
        pref5_e = same_rate_ram5[2]
        state5[12][E5 + promo5_e] = 4
        r_ids5 = torch.tensor([[promo5_e]], dtype=torch.int32, device=device)
        out_ids5 = torch.full_like(r_ids5, -1)
        out_wts5 = torch.zeros_like(r_wts5)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_demand_and_remap(
                *state5,
                r_ids5, r_wts5, None, out_ids5, out_wts5, *_active5[:5],
                1, E5, s_active5, -1, -1,
                canon_meta5[0], canon_meta5[1], canon_meta5[2], canon_meta5[3],
                canon_meta5[4], canon_meta5[5], _active5[5],
                0, 0, 0, None,
                vram_slot_byte_off5, ram_slot_byte_off5, expert_rate_all5, rate_bytes_t, num_rates, 1,
            )
            mod.tiered_moe_wait_and_bind_p8(
                state5[0], state5[1], state5[2],
                state5[3], state5[4], state5[5], state5[6], state5[9], state5[10],
                state5[13], state5[16], state5[18], state5[20],
                _active5[0], _active5[1], _active5[2], _active5[3], _active5[4],
                vram_slot_byte_off5, expert_rate_all5, rate_bytes_t,
                layer_w13_base5, layer_w2_base5,
                1, E5,
                canon_meta5[0], canon_meta5[1], canon_meta5[2], canon_meta5[3],
                canon_meta5[4], canon_meta5[5], _active5[5],
            )
        compute_stream.synchronize()
        worker5.wait_idle()
        assert int(state5[3][E5 + promo5_e].item()) >= 0, (
            f"inclusive partial varrate demand must promote {promo5_e} into persistent VRAM after RAM LRU eviction"
        )
        # Clear promo5_e's ram_slot too so EVERY VRAM slot in layer 1 has ram_slot < 0 before prefetch.
        rs_p = int(state5[4][E5 + promo5_e].item())
        if rs_p >= 0:
            state5[18][rs_p] = -1  # ram_owner[rs_p] = -1
            state5[4][E5 + promo5_e] = -1

        # Verify speculative prefetch (even with bypass_cap >= 64) promotes into persistent VRAM
        # rather than hijacking into bypass-only or setting sc=UINT64_MAX on inclusive partial pools.
        saved_bypass_cap5 = int(state5[2][6].item())
        state5[2][6] = 64  # simulate bypass_cap >= 64 (must NOT trigger partial_varrate_ram bypass)
        w_router5_pref = torch.full((E5, H_pref), -2.0, dtype=torch.bfloat16, device=device)
        w_router5_pref[pref5_e, :] = 10.0
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_direct_prefetch(
                *state5,
                h_in5, nv5, logits5,
                w_router5_pref, None, 1, 1,
                w_router5_pref, None, -1, 0,
                2, 0, 48,
                canon_meta5[0], canon_meta5[1], canon_meta5[2], canon_meta5[3],
                canon_meta5[4], canon_meta5[5],
                0, 0, 0, None,
                vram_slot_byte_off5, ram_slot_byte_off5, expert_rate_all5, rate_bytes_t, num_rates,
            )
        compute_stream.synchronize()
        worker5.wait_idle()
        state5[2][6] = saved_bypass_cap5
        bypass_base5 = int(state5[2][5].item())
        inflight_pref5 = int(state5[5][E5 + pref5_e].item())
        inflight_bypass5 = int(state5[6][E5 + pref5_e].item())
        assert 0 <= inflight_pref5 < bypass_base5 and inflight_bypass5 == 0, (
            f"inclusive partial varrate prefetch (bypass_cap>=64) must stage {pref5_e} into persistent VRAM "
            f"(slot={inflight_pref5}, bypass_base={bypass_base5}, is_bypass={inflight_bypass5})"
        )
    finally:
        worker5.stop()
        control5.close()

    # Case 6: Unconsumed k_dma=1 predictor bypass pins saturating bypass_cap must be reclaimed
    # cleanly by Pass B (`vram_pin_step == step_clock && vram_last_use != step_clock`) rather
    # than falling through to persistent VRAM-only eviction to NVMe.
    L6, E6, s_active6 = 4, 64, 4
    expert_rates6 = [(layer_i + e) % 2 for layer_i in range(L6) for e in range(E6)]
    gen6 = torch.Generator().manual_seed(4252)
    disk_extents6 = [
        torch.randint(1, 255, (rate_list[expert_rates6[idx]],), dtype=torch.uint8, generator=gen6)
        for idx in range(L6 * E6)
    ]
    dev_pool6 = s_active6 * max_slab + 960 * 1024
    host_pool6 = 576 * 1024  # tight disjoint full-fit: 40 VRAM-only + 24 RAM-only per layer, 0 NVMe
    (
        control6, device_pool6, status_out6, layer_weights6, priority_order6,
        vram_slot_byte_off6, ram_slot_byte_off6, state6, canon_meta6, active6,
    ) = _alloc_varrate_harness(
        device=device, L=L6, E=E6, num_rates=num_rates,
        device_pool_bytes=dev_pool6, s_active=s_active6, ring_capacity=256, completion_slots=1024,
    )
    expert_rate_all6 = torch.tensor(expert_rates6, dtype=torch.int32, device=device)
    layer_w13_base6 = torch.zeros((2 * E6,), dtype=torch.int64, device=device)
    layer_w2_base6 = torch.zeros((E6,), dtype=torch.int64, device=device)
    worker6 = _VarRateHostTransferWorker(
        control=control6, device_pool=device_pool6, device_completions=state6[1],
        disk_extents=disk_extents6, host_pool_bytes=host_pool6,
    )
    worker6.start()
    try:
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init_varrate(
                state6[0], state6[1], state6[2],
                layer_weights6, priority_order6,
                expert_rate_all6, rate_bytes_t,
                vram_slot_byte_off6, ram_slot_byte_off6,
                *state6[3:], status_out6,
                L6, E6, num_rates, L6 * E6, L6 * E6, s_active6, s_active6,
                *canon_meta6,
            )
        compute_stream.synchronize()
        worker6.wait_idle()
        assert status_out6.item() == 0

        vram6_init = state6[3].cpu().tolist()
        ram6_init = state6[4].cpu().tolist()
        vram_only6 = [e for e in range(E6) if vram6_init[E6 + e] >= 0 and ram6_init[E6 + e] < 0]
        ram_only6 = [e for e in range(E6) if vram6_init[E6 + e] < 0 and ram6_init[E6 + e] >= 0]
        assert len(vram_only6) > 0 and len(ram_only6) >= 6

        bypass_base6 = int(state6[2][5].item())
        bypass_cap6 = int(state6[2][6].item())
        assert bypass_cap6 >= 4
        next_step6 = int(state6[2][7].item()) + 1
        # Saturate every bypass slot with completed unconsumed predictor pins for next_step6
        # (`vram_pin_step == next_step6`, `vram_last_use == 0`), owned by other cold experts.
        for b in range(bypass_cap6):
            s = bypass_base6 + b
            decoy_e = ram_only6[2 + (b % (len(ram_only6) - 2))]
            state6[13][s] = E6 + decoy_e  # vram_owner
            state6[14][s] = 0             # vram_last_use (unconsumed predictor prefetch)
            state6[15][s] = next_step6    # vram_pin_step == upcoming step_clock
            state6[16][s] = -1            # vram_slot_comp (completed)

        miss_e0, miss_e1 = ram_only6[0], ram_only6[1]
        state6[12][E6 + miss_e0] = 4  # admit_score >= ADMIT_THRESHOLD
        state6[12][E6 + miss_e1] = 4
        cmds_before6 = len(worker6.commands_seen)
        r_ids6 = torch.tensor([[miss_e0, miss_e1]], dtype=torch.int32, device=device)
        r_wts6 = torch.tensor([[0.5, 0.5]], dtype=torch.float32, device=device)
        out_ids6 = torch.full_like(r_ids6, -1)
        out_wts6 = torch.zeros_like(r_wts6)
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_demand_and_remap(
                *state6,
                r_ids6, r_wts6, None, out_ids6, out_wts6, *active6[:5],
                1, E6, s_active6, -1, -1,
                canon_meta6[0], canon_meta6[1], canon_meta6[2], canon_meta6[3],
                canon_meta6[4], canon_meta6[5], active6[5],
                0, 0, 0, None,
                vram_slot_byte_off6, ram_slot_byte_off6, expert_rate_all6, rate_bytes_t, num_rates, 1,
            )
            mod.tiered_moe_wait_and_bind_p8(
                state6[0], state6[1], state6[2],
                state6[3], state6[4], state6[5], state6[6], state6[9], state6[10],
                state6[13], state6[16], state6[18], state6[20],
                active6[0], active6[1], active6[2], active6[3], active6[4],
                vram_slot_byte_off6, expert_rate_all6, rate_bytes_t,
                layer_w13_base6, layer_w2_base6,
                1, E6,
                canon_meta6[0], canon_meta6[1], canon_meta6[2], canon_meta6[3],
                canon_meta6[4], canon_meta6[5], active6[5],
            )
        compute_stream.synchronize()
        worker6.wait_idle()

        cmds6 = worker6.commands_seen[cmds_before6:]
        assert all(cmd[0] == OPCODE_HOST_TO_DEV for cmd in cmds6), (
            f"Pass B bypass reclaim must stream via HOST_TO_DEV only, saw {cmds6}"
        )
        vram6_after = state6[3].cpu().tolist()
        for e in vram_only6:
            assert vram6_after[E6 + e] >= 0, (
                f"saturated unconsumed predictor bypass pins evicted VRAM-only expert {e} to NVMe!"
            )
        for miss_e in (miss_e0, miss_e1):
            off6 = int(layer_w13_base6[2 * miss_e].item()) * 4
            nb6 = rate_list[expert_rates6[E6 + miss_e]]
            assert torch.equal(device_pool6[off6 : off6 + nb6].cpu(), disk_extents6[E6 + miss_e])
    finally:
        worker6.stop()
        control6.close()


@pytest.mark.parametrize(
    "int8,rows,width",
    # The tensor-core kernels need INT8 weights, two rows, and projection widths divisible by 32.
    [(False, 1, 16), (True, 1, 16), (True, 2, 32)],
    ids=["bf16", "int8", "int8-tensor-core"],
)
def test_tiered_moe_cuda_varrate_shadow_recur_scores_mirrored_partial_host_tier(kernel_mod, int8, rows, width):
    """The learned predictor must score and fetch a disk-only expert when a partial variable-rate
    host tier mirrors device memory, so that the two capacities add up to more than the layer."""
    from hyperflare_recipes.components.tiered_moe_offload import quantize_rowwise_int8_packed

    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)
    L, E, H, D, R_in, E_dim, D_attn = 4, 64, 32, 32, width, width, 256
    s_active = 4
    rate_list = [4096, 8192]
    num_rates = len(rate_list)
    expert_rates = [(layer + e) % 2 for layer in range(L) for e in range(E)]
    gen = torch.Generator().manual_seed(906)
    disk_extents = [
        torch.randint(1, 255, (rate_list[rate],), dtype=torch.uint8, generator=gen) for rate in expert_rates
    ]
    # Per layer: 28 device experts, and 40 host slots that mirror them. 28 + 40 > 64, yet 24 are disk-only.
    host_pool_bytes = 960 * 1024
    (
        control, device_pool, status_out, layer_weights, priority_order,
        vram_slot_byte_off, ram_slot_byte_off, state, canon_meta, _active,
    ) = _alloc_varrate_harness(
        device=device, L=L, E=E, num_rates=num_rates,
        device_pool_bytes=s_active * max(rate_list) + 672 * 1024, s_active=s_active,
    )
    expert_rate_all = torch.tensor(expert_rates, dtype=torch.int32, device=device)
    rate_bytes = torch.tensor(rate_list, dtype=torch.int64, device=device)
    worker = _VarRateHostTransferWorker(
        control=control, device_pool=device_pool, device_completions=state[1],
        disk_extents=disk_extents, host_pool_bytes=host_pool_bytes,
    )
    worker.start()
    try:
        compute_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init_varrate(
                state[0], state[1], state[2],
                layer_weights, priority_order,
                expert_rate_all, rate_bytes,
                vram_slot_byte_off, ram_slot_byte_off,
                *state[3:], status_out,
                L, E, num_rates, L * E, L * E, s_active, s_active,
                *canon_meta,
            )
        compute_stream.synchronize()
        worker.wait_idle()
        assert status_out.item() == 0

        target_layer = 1
        assert int(state[2][16 + 4 * target_layer + 1].item()) == 28
        assert int(state[2][16 + 4 * target_layer + 3].item()) == 40
        vram = state[3].cpu().tolist()
        ram = state[4].cpu().tolist()
        disk_only = [e for e in range(E) if vram[E + e] < 0 and ram[E + e] < 0]
        mirrored = [e for e in range(E) if vram[E + e] >= 0 and ram[E + e] >= 0]
        assert len(disk_only) == 24 and mirrored
        target, stale = disk_only[:2]

        def zeros(*shape):
            return torch.zeros(shape, dtype=torch.bfloat16, device=device)

        def ones(*shape):
            return torch.ones(shape, dtype=torch.bfloat16, device=device)

        def weight(tensor):
            return quantize_rowwise_int8_packed(tensor) if int8 else tensor

        shared_w = [
            zeros(D, H), zeros(D, E_dim), ones(D), ones(D),
            zeros(D, 2 * D), zeros(D), zeros(D, 2 * D), zeros(D), zeros(D, 2 * D), zeros(D),
            ones(D), zeros(D_attn, D), zeros(2 * D_attn, D), zeros(D, D_attn),
        ]
        for _ in range(4):
            shared_w.extend([ones(D), zeros(D, D), zeros(D), zeros(D, D), zeros(D), zeros(D, D)])
        # The second-horizon block adds D * 0.25 * silu(1) to its input, so a skipped gate kernel shows.
        shared_w.extend([ones(D), zeros(D, D), ones(D), zeros(D, D), ones(D), ones(D, D) * 0.25])
        shared_w = [weight(t) if t.ndim == 2 else t for t in shared_w]

        # A resident expert pairs with the target, so the top-2 margin threshold falls below both.
        q_nvme_b = torch.full((E,), -5.0, dtype=torch.bfloat16, device=device)
        q_nvme_b[target] = 9.0
        q_nvme_b[mirrored[0]] = 8.0
        logits = torch.zeros((2 * 8 * E + 4 * 8 * D + 2 * 8 * 512,), dtype=torch.float32, device=device)
        # Skipped kernels would leave these behind and send the stale winner to the transfer ring.
        for row in range(rows):
            logits[(8 + row) * E + stale] = 10000.0
        feat = torch.full((2, 8, D), 777.0, dtype=torch.bfloat16, device=device)

        cmds_before = len(worker.commands_seen)
        compute_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_predict_shadow_recur_and_issue(
                *state,
                ones(rows, H),
                torch.tensor([[0, 1]] * rows, dtype=torch.int32, device=device),
                torch.full((rows, 2), 0.5, dtype=torch.float32, device=device),
                torch.tensor([rows], dtype=torch.int32, device=device),
                feat, logits,
                torch.zeros((8, D), dtype=torch.float32, device=device),
                torch.zeros((L, 2, 8, D_attn), dtype=torch.float32, device=device),
                shared_w, weight(zeros(R_in, H)), weight(zeros(D, R_in)), ones(D),
                weight(zeros(E, E_dim)), zeros(4, D), zeros(4, D),
                weight(zeros(E, H)), None, weight(zeros(E, D)), zeros(E),
                0, -1, 0,
                zeros(D), zeros(D), weight(zeros(E, H)), None, weight(zeros(E, D)), q_nvme_b,
                target_layer, 2,
                2, 0, 48, 1.0, 1.0, 1.0, 2.0, 0.0, 2.0, 0.0, 1, 2,
                *canon_meta,
                vram_slot_byte_off=vram_slot_byte_off, ram_slot_byte_off=ram_slot_byte_off,
                expert_rate_all=expert_rate_all, rate_bytes=rate_bytes, num_rates=num_rates,
            )
        compute_stream.synchronize()
        worker.wait_idle()

        assert int(state[2][4].item()) > 0
        assert int(state[2][1].item()) == E, "a mirrored host tier is not disjoint"
        added = feat[1, :rows].float() - feat[0, :rows].float()
        expected = D * 0.25 * torch.nn.functional.silu(torch.tensor(1.0)).item()
        assert (added - expected).abs().max().item() < 0.1, "second-horizon features were not computed"
        for row in range(rows):
            assert logits[(8 + row) * E : (9 + row) * E].argmax().item() == target
        fetched = [cmd[1] for cmd in worker.commands_seen[cmds_before:] if cmd[0] == OPCODE_DISK_TO_HOST]
        assert fetched == [target_layer * E + target]
    finally:
        worker.stop()
        control.close()


def _ref_demand_remap(
    route_ids: list[list[int]],
    route_weights: list[list[float]],
    *,
    E: int,
    s_cap: int,
    n_tok: int,
    tile_start: int = -1,
    tile_end: int = -1,
    direct_p8_mode: int = 0,
) -> tuple[list[int], list[list[int]], list[list[float]]]:
    """Reference ascending bitmask deduplication and remap for demand_and_remap verification."""
    present = set()
    for t in range(min(n_tok, len(route_ids))):
        for e in route_ids[t]:
            if 0 <= e < E and (tile_start < 0 or tile_start <= e < tile_end):
                present.add(e)
    active_ids = sorted(present)[:s_cap]
    exp_to_loc = {e: pos for pos, e in enumerate(active_ids)}
    out_ids: list[list[int]] = []
    out_wts: list[list[float]] = []
    for t, (row_e, row_w) in enumerate(zip(route_ids, route_weights)):
        r_out_e: list[int] = []
        r_out_w: list[float] = []
        for e, w in zip(row_e, row_w):
            if t < n_tok and e in exp_to_loc:
                r_out_e.append(e if direct_p8_mode else exp_to_loc[e])
                r_out_w.append(w)
            else:
                r_out_e.append(-1 if direct_p8_mode else 0)
                r_out_w.append(0.0)
        out_ids.append(r_out_e)
        out_wts.append(r_out_w)
    return active_ids, out_ids, out_wts


@pytest.mark.parametrize("E", [1, 7, 31, 32, 33, 65, 383, 384, 385, 1024])
def test_tiered_moe_cuda_demand_remap_parallel_bitmask_arbitrary_experts(kernel_mod, E):
    """Verify CTA-parallel bitmask deduplication across arbitrary E, duplicates, truncation, tiles, and modes."""
    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)
    L, slab_bytes = 1, 4096
    s_active = min(max(E, 8), 256)
    vram_slots = E

    disk_slabs = torch.zeros((L * E, slab_bytes), dtype=torch.uint8)
    control, device_pool, status_out, layer_weights, priority_order, state, active = _alloc_harness(
        device=device, L=L, E=E, slab_bytes=slab_bytes, vram_slots=vram_slots, s_active=s_active,
        ring_capacity=64, completion_slots=256,
    )
    worker = _HostTransferWorker(
        control=control, device_pool=device_pool, device_completions=state[1],
        disk_slabs=disk_slabs, host_pool_bytes=0,
        ring_capacity=64, completion_slots=256, use_device_completions=True,
    )
    worker.start()
    try:
        compute_stream.wait_stream(torch.cuda.default_stream(device))
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init(
                state[0], state[1], state[2], layer_weights, priority_order,
                *state[3:], status_out, L, E, slab_bytes, E, E, s_active, s_active,
            )
        compute_stream.synchronize()
        assert status_out.item() == 0
        assert state[2][12].item() == 1

        # Build cases covering T_cap=7 (C=1) and T_cap=28 (C=4), duplicates across and within tokens,
        # boundary experts (0, 31, 32, E-1), invalid entries (-1, E), partial valid tokens, and tile filtering.
        gen = torch.Generator().manual_seed(1000 + E)
        for T_cap, top_k, n_tok, s_cap_call, tile_start, tile_end, direct_p8 in (
            (7, 10, 7, s_active, -1, -1, 0),
            (7, 10, 4, s_active, -1, -1, 1),
            (28, 10, 28, s_active, -1, -1, 1),
            (28, 10, 19, min(s_active, 5), -1, -1, 0),
            (28, 10, 19, min(s_active, 5), -1, -1, 1),
            (28, 10, 0, s_active, -1, -1, 1),
            (28, 10, 28, s_active, max(0, E // 3), max(1, (2 * E) // 3), 0),
        ):
            r_ids_cpu = torch.randint(0, E, (T_cap, top_k), dtype=torch.int32, generator=gen)
            # Inject intentional duplicates within token 0 and across tokens 0..T_cap-1, plus boundary & invalid IDs.
            r_ids_cpu[0, 0] = E - 1
            r_ids_cpu[0, 1] = 0
            r_ids_cpu[0, 2] = E - 1
            if top_k >= 5:
                r_ids_cpu[0, 3] = -1
                r_ids_cpu[0, 4] = E
            if T_cap >= 3 and E > 32:
                r_ids_cpu[1, 0] = 31
                r_ids_cpu[2, 0] = 32
                r_ids_cpu[2, 1] = 31
            r_wts_cpu = torch.linspace(0.05, 0.95, T_cap * top_k, dtype=torch.float32).reshape(T_cap, top_k)

            r_ids = r_ids_cpu.to(device)
            r_wts = r_wts_cpu.to(device)
            nv = torch.tensor([n_tok], dtype=torch.int32, device=device)
            out_ids = torch.full_like(r_ids, -77)
            out_wts = torch.full_like(r_wts, -7.0)
            active[1].fill_(999)

            compute_stream.wait_stream(torch.cuda.default_stream(device))
            with torch.cuda.stream(compute_stream):
                mod.tiered_moe_demand_and_remap(
                    *state, r_ids, r_wts, nv, out_ids, out_wts, *active,
                    0, E, s_cap_call, tile_start, tile_end,
                    None, None, None, None, None, None, None,
                    0, 0, 0, None, None, None, None, None, 1, direct_p8,
                )
            compute_stream.synchronize()

            exp_active, exp_out_ids, exp_out_wts = _ref_demand_remap(
                r_ids_cpu.tolist(), r_wts_cpu.tolist(),
                E=E, s_cap=min(s_cap_call, 256), n_tok=n_tok,
                tile_start=tile_start, tile_end=tile_end, direct_p8_mode=direct_p8,
            )
            u = int(active[0].item())
            assert u == len(exp_active)
            assert active[1][:u].cpu().tolist() == exp_active
            assert all(x == -1 for x in active[1][u : min(s_cap_call, 256)].cpu().tolist())
            assert out_ids.cpu().tolist() == exp_out_ids
            out_wts_rows = out_wts.cpu().tolist()
            assert len(out_wts_rows) == len(exp_out_wts)
            for got_row, exp_row in zip(out_wts_rows, exp_out_wts):
                assert got_row == pytest.approx(exp_row)
            for pos, e in enumerate(exp_active):
                assert int(active[2][pos].item()) == int(state[3][e].item())
                assert int(active[3][pos].item()) == -1
                assert int(active[4][pos].item()) == 0

        # Out-of-range E rejection contract must fail cleanly without mutating active_count.
        r_bad = torch.zeros((1, 2), dtype=torch.int32, device=device)
        w_bad = torch.ones((1, 2), dtype=torch.float32, device=device)
        for bad_E in (0, 1025):
            active[0].fill_(123)
            with pytest.raises(RuntimeError, match="E must be in"):
                mod.tiered_moe_demand_and_remap(
                    *state, r_bad, w_bad, None, r_bad.clone(), w_bad.clone(), *active,
                    0, bad_E, s_active, -1, -1,
                )
            assert int(active[0].item()) == 123
    finally:
        worker.stop()
        control.close()


def test_tiered_moe_cuda_demand_remap_zero_miss_fast_path_skips_control_header(kernel_mod):
    """Verify partial-VRAM 0-miss, 0-inflight layers resolve hits without reading PCIe ControlHeader."""
    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)
    L, E, slab_bytes = 1, 384, 4096
    s_active = 256
    # Partial VRAM: 256 bypass + 96 persistent slots (< E=384) so dir_meta[12] == 0.
    vram_slots = 352
    ram_slots = 384

    disk_slabs = torch.zeros((L * E, slab_bytes), dtype=torch.uint8)
    control, device_pool, status_out, layer_weights, priority_order, state, active = _alloc_harness(
        device=device, L=L, E=E, slab_bytes=slab_bytes, vram_slots=vram_slots, s_active=s_active,
        ring_capacity=128, completion_slots=512,
    )
    worker = _HostTransferWorker(
        control=control, device_pool=device_pool, device_completions=state[1],
        disk_slabs=disk_slabs, host_pool_bytes=ram_slots * slab_bytes,
        ring_capacity=128, completion_slots=512, use_device_completions=True,
    )
    worker.start()
    try:
        compute_stream.wait_stream(torch.cuda.default_stream(device))
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init(
                state[0], state[1], state[2], layer_weights, priority_order,
                *state[3:], status_out, L, E, slab_bytes, E, E, s_active, s_active,
            )
        compute_stream.synchronize()
        assert status_out.item() == 0
        assert state[2][12].item() == 0

        vram_slots_l0 = state[3].cpu().tolist()
        ram_slots_l0 = state[4].cpu().tolist()
        resident = [e for e, s in enumerate(vram_slots_l0) if s >= 0]
        assert len(resident) >= 64
        assert all(ram_slots_l0[e] >= 0 for e in resident)

        # Stop the host worker and replace state[0] with a 0-length CUDA tensor (null data_ptr)
        # so any ControlHeader dereference during the 0-miss, 0-inflight hit-only path fails
        # with an illegal memory access.
        worker.stop()
        null_control_state = [torch.empty((0,), dtype=torch.uint8, device=device), *state[1:]]
        assert null_control_state[0].data_ptr() == 0

        gen = torch.Generator().manual_seed(38428)
        pick_idx = torch.randint(0, len(resident), (28, 10), generator=gen)
        r_ids_list = [[resident[int(j)] for j in row] for row in pick_idx.tolist()]
        r_ids = torch.tensor(r_ids_list, dtype=torch.int32, device=device)
        r_wts = torch.full((28, 10), 0.1, dtype=torch.float32, device=device)

        for direct_p8, inline_wait in ((1, False), (0, False), (0, True)):
            step_before = int(state[2][7].item())
            hits_before = int(state[2][13].item())
            admit_before = state[12].cpu().clone()
            out_ids = torch.full_like(r_ids, -99)
            out_wts = torch.full_like(r_wts, -1.0)
            compute_stream.wait_stream(torch.cuda.default_stream(device))
            with torch.cuda.stream(compute_stream):
                if inline_wait:
                    mod.tiered_moe_demand_and_wait(
                        *null_control_state, r_ids, r_wts, None, out_ids, out_wts, *active,
                        0, E, s_active, -1, -1,
                    )
                else:
                    mod.tiered_moe_demand_and_remap(
                        *null_control_state, r_ids, r_wts, None, out_ids, out_wts, *active,
                        0, E, s_active, -1, -1,
                        None, None, None, None, None, None, None,
                        0, 0, 0, None, None, None, None, None, 1, direct_p8,
                    )
            compute_stream.synchronize()

            exp_active, exp_out_ids, exp_out_wts = _ref_demand_remap(
                r_ids_list, r_wts.cpu().tolist(),
                E=E, s_cap=s_active, n_tok=28, direct_p8_mode=direct_p8,
            )
            u = int(active[0].item())
            assert u == len(exp_active)
            assert active[1][:u].cpu().tolist() == exp_active
            assert out_ids.cpu().tolist() == exp_out_ids
            out_wts_rows = out_wts.cpu().tolist()
            assert len(out_wts_rows) == len(exp_out_wts)
            for got_row, exp_row in zip(out_wts_rows, exp_out_wts):
                assert got_row == pytest.approx(exp_row)
            assert int(state[2][7].item()) == step_before + 1
            assert int(state[2][13].item()) == hits_before + u
            new_step = step_before + 1
            admit_after = state[12].cpu()
            for pos, e in enumerate(exp_active):
                vs = vram_slots_l0[e]
                rs = ram_slots_l0[e]
                assert int(active[2][pos].item()) == vs
                assert int(active[3][pos].item()) == -1
                assert int(active[4][pos].item()) == 0
                assert int(state[14][vs].item()) == new_step
                assert int(state[15][vs].item()) == new_step
                assert int(state[19][rs].item()) == new_step
                assert int(admit_after[e].item()) == min(16, int(admit_before[e].item()) + 1)
    finally:
        worker.stop()
        control.close()


def test_tiered_moe_cuda_demand_remap_mixed_hit_inflight_miss_and_deterministic_eviction(kernel_mod):
    """Verify mixed VRAM hits, inflight retire/pin, RAM/disk misses, and deterministic exclusive victim selection."""
    device = torch.device("cuda:0")
    mod = kernel_mod
    compute_stream = torch.cuda.Stream(device=device)
    L, E, slab_bytes = 1, 384, 4096
    s_active = 64
    # Partial VRAM (64 bypass + 64 persistent) + partial exclusive RAM (200 slots) + disk-only tail.
    vram_slots = 128
    ram_slots = 200

    gen = torch.Generator().manual_seed(9876)
    disk_slabs = torch.randint(1, 255, (L * E, slab_bytes), dtype=torch.uint8, generator=gen)
    control, device_pool, status_out, layer_weights, priority_order, state, active = _alloc_harness(
        device=device, L=L, E=E, slab_bytes=slab_bytes, vram_slots=vram_slots, s_active=s_active,
        ring_capacity=256, completion_slots=512,
    )
    worker = _HostTransferWorker(
        control=control, device_pool=device_pool, device_completions=state[1],
        disk_slabs=disk_slabs, host_pool_bytes=ram_slots * slab_bytes,
        ring_capacity=256, completion_slots=512, use_device_completions=True,
    )
    worker.start()
    try:
        compute_stream.wait_stream(torch.cuda.default_stream(device))
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_init(
                state[0], state[1], state[2], layer_weights, priority_order,
                *state[3:], status_out, L, E, slab_bytes, E, E, s_active, s_active,
            )
        compute_stream.synchronize()
        assert status_out.item() == 0
        assert state[2][12].item() == 0

        vram_init = state[3].cpu().tolist()
        ram_init = state[4].cpu().tolist()
        vram_hits = [e for e in range(E) if vram_init[e] >= 0]
        ram_only = [e for e in range(E) if vram_init[e] < 0 and ram_init[e] >= 0]
        disk_only = [e for e in range(E) if vram_init[e] < 0 and ram_init[e] < 0]
        assert len(vram_hits) >= 20 and len(ram_only) >= 10 and len(disk_only) >= 10

        # Deterministic cross-warp victim selection check under exclusive RAM (use_excl_d2h=True):
        # Give one resident slot in warp 0 (offset < 32) and one in warp 1 (offset >= 32) the
        # identical lowest last_use=5 and admit_score=2; the lower-warp slot must win deterministically.
        vbase = int(state[2][16].item())
        vcap = int(state[2][17].item())
        assert vcap >= 8
        occupied_offsets: list[int] = []
        for i in range(vcap):
            s = vbase + i
            own = int(state[13][s].item())
            if own >= 0:
                occupied_offsets.append(i)
                state[14][s] = 100 + i
                state[12][own] = 2
        tie_off_lo = occupied_offsets[0]
        tie_off_hi = next(off for off in occupied_offsets if off >= 32)
        assert tie_off_lo < 32 and tie_off_hi >= 32
        tied_e_lo = int(state[13][vbase + tie_off_lo].item())
        tied_e_hi = int(state[13][vbase + tie_off_hi].item())
        assert tied_e_lo >= 0 and tied_e_hi >= 0
        state[14][vbase + tie_off_lo] = 5
        state[14][vbase + tie_off_hi] = 5

        # Prepare a completed VRAM inflight transfer, a still-pending VRAM inflight transfer, and
        # a completed RAM inflight transfer (`ram_inflight_slot`) retired in Phase 2b.
        bypass_base = int(state[2][5].item())
        done_e = disk_only[0]
        pending_e = disk_only[1]
        ram_retire_e = disk_only[5]
        done_slot = bypass_base + 0
        pending_slot = bypass_base + 1
        device_pool[done_slot].copy_(disk_slabs[done_e].to(device))
        state[1][200] = 55  # dev_comp[200] already >= cookie 55
        state[5][done_e] = done_slot
        state[6][done_e] = 1
        state[7][done_e] = 200
        state[8][done_e] = 55
        state[13][done_slot] = done_e

        state[1][201] = 0   # dev_comp[201] < cookie 77 (still pending)
        state[5][pending_e] = pending_slot
        state[6][pending_e] = 1
        state[7][pending_e] = 201
        state[8][pending_e] = 77
        state[13][pending_slot] = pending_e

        donor_ram_e = ram_only[-1]
        ram_retire_slot = ram_init[donor_ram_e]
        state[4][donor_ram_e] = -1
        state[18][ram_retire_slot] = -1
        worker.host_pool[ram_retire_slot * slab_bytes : (ram_retire_slot + 1) * slab_bytes].copy_(
            disk_slabs[ram_retire_e]
        )
        state[1][202] = 66  # dev_comp[202] already >= cookie 66
        state[9][ram_retire_e] = ram_retire_slot
        state[10][ram_retire_e] = 202
        state[11][ram_retire_e] = 66
        state[20][ram_retire_slot] = 202

        # Route 28 tokens (C=4) mixing: VRAM hits (excluding tied victims), completed VRAM inflight,
        # pending VRAM inflight, RAM-only misses, a completed RAM inflight retired into a RAM hit,
        # and disk-only misses.
        safe_hits = [e for e in vram_hits if e not in (tied_e_lo, tied_e_hi)][:6]
        ram_misses = ram_only[:2]
        disk_misses = disk_only[2:5]
        for e in ram_misses:
            state[12][e] = 4  # admit_score >= ADMIT_THRESHOLD for exclusive promotion

        active_set = safe_hits + [done_e, pending_e, ram_retire_e] + ram_misses + disk_misses
        r_ids_list = [
            [active_set[(t * 3 + k) % len(active_set)] for k in range(10)]
            for t in range(28)
        ]
        r_ids = torch.tensor(r_ids_list, dtype=torch.int32, device=device)
        r_wts = torch.full((28, 10), 0.1, dtype=torch.float32, device=device)
        out_ids = torch.full_like(r_ids, -1)
        out_wts = torch.full_like(r_wts, -1.0)

        hits_before = int(state[2][13].item())
        ram_hits_before = int(state[2][14].item())
        nvme_before = int(state[2][15].item())
        cmds_before = len(worker.commands_seen)

        compute_stream.wait_stream(torch.cuda.default_stream(device))
        with torch.cuda.stream(compute_stream):
            mod.tiered_moe_demand_and_remap(
                *state, r_ids, r_wts, None, out_ids, out_wts, *active,
                0, E, s_active, -1, -1,
            )
        compute_stream.synchronize()
        worker.wait_idle()

        exp_active, exp_out_ids, exp_out_wts = _ref_demand_remap(
            r_ids_list, r_wts.cpu().tolist(), E=E, s_cap=s_active, n_tok=28, direct_p8_mode=0,
        )
        u = int(active[0].item())
        assert u == len(exp_active)
        assert active[1][:u].cpu().tolist() == exp_active
        assert out_ids.cpu().tolist() == exp_out_ids
        out_wts_rows = out_wts.cpu().tolist()
        assert len(out_wts_rows) == len(exp_out_wts)
        for got_row, exp_row in zip(out_wts_rows, exp_out_wts):
            assert got_row == pytest.approx(exp_row)

        # Completed VRAM & RAM inflights retired; pending VRAM inflight stayed pinned with its wait cookie.
        assert int(state[5][done_e].item()) == -1
        assert int(state[9][ram_retire_e].item()) == -1
        pos_done = exp_active.index(done_e)
        pos_pend = exp_active.index(pending_e)
        assert int(active[2][pos_done].item()) == done_slot and int(active[3][pos_done].item()) == -1
        assert int(active[2][pos_pend].item()) == pending_slot and int(active[3][pos_pend].item()) == 201
        assert int(active[4][pos_pend].item()) == 77

        # Counters match exact hit / RAM-miss (including retired ram_retire_e) / NVMe-miss counts.
        assert int(state[2][13].item()) == hits_before + len(safe_hits) + 2
        assert int(state[2][14].item()) == ram_hits_before + len(ram_misses) + 1
        assert int(state[2][15].item()) == nvme_before + len(disk_misses)

        # Verify retired ram_retire_e promoted from RAM (HOST_TO_DEV, not DISK_TO_DEV) and
        # exclusive D2H demotion picked cross-warp tied_e_lo (offset < 32) before tied_e_hi (offset >= 32).
        new_cmds = worker.commands_seen[cmds_before:]
        h2d_extents = [ext for op, ext, _, _ in new_cmds if op == OPCODE_HOST_TO_DEV]
        d2d_extents = [ext for op, ext, _, _ in new_cmds if op == OPCODE_DISK_TO_DEV]
        assert ram_retire_e in h2d_extents and ram_retire_e not in d2d_extents
        d2h_extents = [ext for op, ext, _, _ in new_cmds if op == OPCODE_DEV_TO_HOST]
        assert len(d2h_extents) >= 2 and d2h_extents[0] == tied_e_lo and d2h_extents[1] == tied_e_hi

        # Complete pending_e and verify every transferred miss slab matches disk bytes exactly.
        state[1][201] = 77
        for miss_e in ram_misses + [ram_retire_e] + disk_misses:
            pos = exp_active.index(miss_e)
            slot = int(active[2][pos].item())
            assert slot >= 0
            assert torch.equal(device_pool[slot].cpu(), disk_slabs[miss_e])
    finally:
        worker.stop()
        control.close()
