# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Replay prefill on top of pending expert transfers using the real CUDA allocator."""

import os
from types import SimpleNamespace

import pytest
import torch

if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
    pytest.skip("set FLARE_RUN_CUDA_TESTS=1 to run CUDA offload tests", allow_module_level=True)

from tests.components import test_cross_layer_rate_slabs_cuda as slabs
from hyperflare_recipes.components.tiered_moe import ops, prefill_workspace as workspace

kernel_cache_dir = slabs.kernel_cache_dir
kernel_mod = slabs.kernel_mod


def _capture(directory, cache_dir):
    d = directory
    lease = workspace.PrefillWorkspace(SimpleNamespace(
        cache_dir=str(cache_dir), device_pool=d.pool, control_tensor=d.state[0], device_completions=d.state[1],
        comp_slot_expected=d.expected, dir_meta=d.meta, vram_slot_byte_off=d.vo, rate_slabs=d.slabs,
        vram_slot=d.state[3], inflight_slot=d.state[5], inflight_is_bypass=d.state[6],
        inflight_n_cmds=d.canon[2], vram_owner=d.state[13], vram_last_use=d.state[14],
        vram_pin_step=d.state[15], vram_slot_comp=d.state[16], vram_slot_cookie=d.state[17],
        vram_slot_n_cmds=d.canon[0], vram_slot_needs_unpack=d.canon[5],
    ))
    calls = [SimpleNamespace(target=getattr(torch.ops.flare, name.split("::")[1]).default)
             for name in (workspace._PLAN, workspace._WAVE)]
    forward = SimpleNamespace(backend=SimpleNamespace(invocations=calls))
    capture_stream = torch.cuda.Stream()
    graphs = []
    d.meta.zero_()
    for size, poison in ((24 << 20, 137), (18 << 20, 197)):
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        capture_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.graph(graph, pool=lease.pool.id, stream=capture_stream), lease.capture(forward):
            buffer = torch.empty((size,), dtype=torch.uint8, device=d.pool.device)
            offset = buffer.data_ptr() - d.pool.data_ptr()
            buffer.fill_(poison)
            del buffer
        lease.verify_graph(graph)
        graph.instantiate()
        graph.replay()
        torch.cuda.synchronize()
        assert workspace.GUARD <= offset <= workspace.END - size
        assert (d.pool[offset:offset + size] == poison).all()
        graphs.append((graph, size, poison, offset))
    assert lease.used == 24 << 20
    return lease, graphs


def _forecast(d, cache_dir, branch, offset, size):
    # Force a saved-victim replacement on layer 4, inside the poison span.
    device = d.pool.device
    layer, experts, rows, width = 4, 384, 16, 5120
    base = layer * experts
    slots = d.state[3][base:base + experts:2].long()
    candidate = int(torch.where(slots < 0)[0][0]) * 2
    target = base + candidate
    # Physical order differs from resident rank after spreading the workspace.
    starts = d.vo[slots.clamp_min(0)]
    covered = (slots >= 0) & (starts >= offset) & (starts + d.sizes[0] <= offset + size)
    resident = base + 2 * int(torch.where(covered)[0][0])
    slot = d.state[3][resident].item()
    assert slot >= 0 and d.state[3][target].item() < 0
    pins = d.state[15]
    pins[d.slots[:d.begin[1].item()].long()] = 1 << 62
    pins[slot] = 0
    heat = d.state[12][1].view(torch.float32)
    heat[resident], heat[target] = 1.0, 2.0
    x = torch.zeros((rows, width), dtype=torch.bfloat16, device=device)
    gate = torch.zeros((experts, width), dtype=x.dtype, device=device)
    bias = torch.zeros(experts, device=device)
    residual = x.new_ones((rows, 4, width))
    residual[:-1, 0, 0] = 0
    mix = torch.eye(4, device=device).repeat(rows, 1, 1)
    pre = mix[:, 0].contiguous()
    history = torch.zeros((8, 20), device=device)
    history[1, :16] = mix[0].flatten()
    history[1, 16] = 1
    norm = x.new_ones(width)
    bias[:6] = 0.22
    gate[candidate, 0], norm[0] = 1, 2
    count = torch.full((1,), rows, dtype=torch.int32, device=device)
    token = torch.empty(1, dtype=x.dtype, device=device)
    reads = [*d.state[:2], *d.state[3:], *d.canon, d.expected]
    scratch = [torch.empty(17 * experts, device=device), gate, bias, torch.empty_like(count)]
    ops._op_router_mix(residual, mix, mix, pre, count, history, x, 0, cache_dir)
    ops._op_fork_direct_prefetch(
        d.meta, reads, token, scratch, x, count, x, gate, bias, None, None,
        layer, 0, 0, 0, 1, 2, 48, branch.cuda_stream, cache_dir,
        vram_slot_byte_off=d.vo, ram_slot_byte_off=d.ro, expert_rate_all=d.rates,
        rate_bytes=d.sizes, num_rates=d.sizes.numel(), router_kind=1, router_top_k=6,
        rate_slabs=d.slabs, early_norm=norm,
    )
    ops._op_join_predict(d.meta, token, x, gate, bias, None, x, branch.cuda_stream)
    return layer, candidate, target, slot, d.forecasts[layer].clone(), d.state[5][target].clone()


def test_prefill_workspace_drains_and_retires_forecast(kernel_mod, kernel_cache_dir, monkeypatch):
    # A scaled window exercises all directory entries with a small transfer volume.
    monkeypatch.setattr(workspace, "GUARD", 2 << 20)
    monkeypatch.setattr(workspace, "CAPACITY", 32 << 20)
    monkeypatch.setattr(workspace, "END", workspace.GUARD + workspace.CAPACITY)
    rates = torch.arange(384).expand(40, 384) % 2
    d = slabs.Directory(kernel_mod, rates, 40 << 20, 96, shared=True, draft=False,
                        sizes=(4096, 8192), saved=True, refill=True, decayed=True, workspace_end=workspace.END)
    lease, graphs = _capture(d, kernel_cache_dir)
    branch = torch.cuda.Stream()
    with d.live() as stream:
        for i, (graph, size, poison, offset) in enumerate(graphs):
            if i:
                d.init()
            d.visit(0, [0])
            bypass, capacity = d.meta[5:7].tolist()
            ring = d.vo[bypass:bypass + capacity]
            assert workspace.END <= ring[0].item() < workspace.END + 8192
            assert (ring.diff() == 8192).all()
            layer, candidate, target, slot, pending, destination = _forecast(
                d, str(kernel_cache_dir), branch, offset, size
            )
            # No CPU fence or worker wait between the forecast and graph replay.
            graph.replay()
            stream.synchronize()
            assert pending.item() == target and destination.item() == slot
            assert offset <= d.vo[slot].item() < offset + size
            assert (d.pool[offset:offset + size] == poison).all()
            assert d.state[5][target].item() == -1 and d.owner[slot].item() == -1
            _, slots = d.visit(layer, [candidate])
            loc = int(d.vo[slots[0]])
            data = d.worker.disk_extents[target]
            assert torch.equal(d.pool[loc:loc + data.numel()].cpu(), data)
            assert d.forecasts[layer].item() == -1
            d.check()
    assert not lease.failed


def test_workspace_copy_preserves_bits_and_avoids_dynamic_memcpy_nodes():
    lease = workspace.PrefillWorkspace.__new__(workspace.PrefillWorkspace)
    lease.storage = torch.zeros(8192, dtype=torch.uint8, device="cuda")
    # Match the 64-byte BF16 vectors of the captured prefill forward, including NaN payloads.
    source = lease.storage[256:320].view(torch.bfloat16)
    target = lease.storage[:64].view(torch.bfloat16)
    external = torch.empty_like(source)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        lease.copy(target, source)
        lease.copy(external, target)
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph, stream=stream):
        lease.copy(target, source)
        lease.copy(external, target)
    lease.verify_graph(graph)
    graph.instantiate()
    torch.cuda.current_stream().wait_stream(stream)
    for payload in (0x7fc1, 0x8000, 0xffff, 0):
        source.view(torch.uint16).fill_(payload)
        graph.replay()
        assert torch.equal(external.view(torch.uint8), source.view(torch.uint8))
