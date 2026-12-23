# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Accepted Mamba replay across verification widths, inactive rows, and snapshots."""

import gc
import os

import pytest
import torch

pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                                reason="requires an explicitly assigned CUDA device")


@pytest.mark.parametrize("autotune", [False, True])
@pytest.mark.parametrize("prime", [True, False])
@pytest.mark.parametrize("heads,groups", [(16, 4), (128, 8)])
@torch.no_grad()
def test_replay_width_transitions_and_snapshot_branch(autotune, prime, heads, groups):
    from b12x.preparation import PreparationSession
    from hyperflare_recipes.components.mamba import PreparedMambaUpdate
    from hyperflare_recipes.components.mamba_speculation import PreparedMambaReplay, PreparedMambaVerification
    from ignition.components.state import StateLayout, StateStorage
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.scratch import ScratchArena

    torch.manual_seed(901)
    dim, n, ring, layers, batch = 64, 128, 16, 2, 3
    specs = []
    for layer in range(layers):
        specs.extend(((f"{layer}.state", (heads, dim, n), torch.bfloat16),
            (f"{layer}.x", (heads, ring, dim), torch.bfloat16),
            (f"{layer}.b", (groups, ring, n), torch.bfloat16),
            (f"{layer}.dt", (heads, ring), torch.float32)))
    specs.extend((("ring", (1,), torch.int32), ("pending", (1,), torch.int32)))
    layout = StateLayout.from_specs(specs)
    pool = StateStorage.allocate(layout, 6, "cuda:0")
    regions = [tuple(layout.region(f"{i}.{field}") for field in ("state", "x", "b", "dt")) for i in range(layers)]
    states = [pool.region(f"{i}.state") for i in range(layers)]
    for state in states:
        state[1:].normal_(std=.1)
    oracle = [s.float().clone() for s in states]
    A = -torch.rand((layers, heads), device="cuda") * 2 - .2
    D = torch.randn((layers, heads), device="cuda", dtype=torch.bfloat16)
    bias = torch.full((layers, heads), -3., device="cuda", dtype=torch.bfloat16)
    rows = torch.tensor([2, 1, 3], dtype=torch.int64, device="cuda")
    lengths, accepted = (torch.zeros(batch, dtype=torch.int32, device="cuda") for _ in range(2))
    workspace = ScratchArena("cuda:0")
    graphs, operands, replayers = {}, {}, {}
    with PreparationSession(device="cuda:0", autotune=autotune, prime=prime) as session:
        for width in range(8, 0, -1):
            replay = PreparedMambaReplay(pool.backing, layout, regions, A,
                ring_region=layout.region("ring"), count_region=layout.region("pending"), ring_length=ring)
            ring_start = torch.zeros(pool.backing.shape[0], dtype=torch.int32, device="cuda")
            pending_count = torch.zeros_like(ring_start)
            records, updates, arguments = [], [], []
            cu = torch.zeros(batch + 1, dtype=torch.int32, device="cuda")
            for layer in range(layers):
                tokens = batch * width
                args = dict(x=torch.randn((tokens, heads, dim), device="cuda", dtype=torch.bfloat16) * .2,
                    dt=torch.randn((tokens, heads), device="cuda", dtype=torch.bfloat16) * .1,
                    B=torch.randn((tokens, groups, n), device="cuda", dtype=torch.bfloat16) * .2,
                    C=torch.randn((tokens, groups, n), device="cuda", dtype=torch.bfloat16) * .2,
                    A=A[layer], D=D[layer], dt_bias=bias[layer], recurrent_state=states[layer], cu_seqlens=cu,
                    initial_state_indices=rows, final_state_indices=rows,
                    state_is_fresh=torch.zeros(batch, dtype=torch.bool, device="cuda"),
                    num_seqs=torch.tensor([batch], dtype=torch.int32, device="cuda"),
                    num_tokens=torch.zeros(1, dtype=torch.int32, device="cuda"),
                    out=torch.zeros((tokens, heads, dim), device="cuda", dtype=torch.bfloat16))
                record = tuple(pool.region(f"{layer}.{field}") for field in ("x", "b", "dt"))
                update = (PreparedMambaUpdate(args, session=session, name=f"decode{layer}") if width == 1 else
                    PreparedMambaVerification(args, record, ring_start, pending_count, rows,
                        width=width, session=session, workspace=workspace, name=f"verify{width}.{layer}"))
                updates.append(update)
                arguments.append(args)
                records.append(record)
            workspace.finalize()

            def forward(replay=replay, updates=tuple(updates), arguments=tuple(arguments),
                        records=tuple(records), width=width):
                ring_start, pending_count = replay.prepare(rows, lengths, width=width)
                for update, args, record in zip(updates, arguments, records, strict=True):
                    output = (update(args) if width == 1 else
                              update(args, record, ring_start, pending_count, rows))
                    args["out"].copy_(output)
                if width > 1:
                    replay.commit(accepted, rows, lengths, ring_start, pending_count, width=width)

            forward = compile_forward(forward)
            forward()
            graph = torch.cuda.CUDAGraph()
            with session.capture(), torch.cuda.graph(graph):
                forward()
            graphs[width], operands[width], replayers[width] = (graph, forward, tuple(updates)), arguments, replay
        session.freeze()
        groups_for_head = torch.arange(heads, device="cuda") // (heads // groups)
        rounds = [(2, (2, 1, 0), (2, 1, 0))] * 5
        rounds += [(8, (8, 4, 0), (3, 2, 0)), (1, (1, 0, 1), (1, 0, 1)),
                   (4, (4, 4, 1), (1, 3, 1)), (8, (8, 2, 0), (7, 1, 0)), (1, (1, 1, 0), (1, 1, 0))]
        rounds += [(3, (3, 1, 0), (2, 1, 0)), (7, (7, 4, 0), (6, 1, 0)),
                   (5, (5, 0, 3), (1, 0, 2)), (6, (6, 2, 0), (5, 2, 0)), (1, (1, 1, 1), (1, 1, 1))]
        for iteration, (width, sizes, commits) in enumerate(rounds):
            if iteration == 8:
                pool.backing[4].copy_(pool.backing[2])
                for value in oracle:
                    value[4].copy_(value[2])
                rows[0] = 4
            row_values = rows.cpu().tolist()
            lengths.copy_(torch.tensor(sizes, device="cuda"))
            accepted.copy_(torch.tensor(commits, device="cuda"))
            ends = [0]
            for length in sizes:
                ends.append(ends[-1] + length)
            args_list = operands[width]
            args_list[0]["cu_seqlens"].copy_(torch.tensor(ends, device="cuda"))
            for args in args_list:
                args["x"].normal_(std=.2)
                args["num_tokens"].fill_(sum(sizes))
            before = pool.backing.clone()
            gc.collect()
            torch.cuda.synchronize()
            allocations = torch.cuda.memory_stats()["allocation.all.allocated"]
            graphs[width][0].replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocations
            changed = {slot for slot, length in zip(row_values, sizes, strict=True) if length}
            for slot in set(range(pool.backing.shape[0])) - changed:
                assert torch.equal(pool.backing[slot], before[slot])
            for layer, args in enumerate(args_list):
                expected = []
                for row, (length, count, slot) in enumerate(zip(sizes, commits, row_values, strict=True)):
                    value = oracle[layer][slot].clone()
                    for token in range(length):
                        i = ends[row] + token
                        dt = torch.nn.functional.softplus(args["dt"][i].float() + bias[layer].float())
                        x = args["x"][i].float()
                        B, C = (args[key][i, groups_for_head].float() for key in ("B", "C"))
                        value = value * (dt * A[layer]).exp()[:, None, None] + x[:, :, None] * (dt[:, None] * B)[:, None]
                        expected.append((value * C[:, None]).sum(-1) + D[layer].float()[:, None] * x)
                        if token + 1 == count:
                            oracle[layer][slot].copy_(value)
                    if width == 1 and length:
                        oracle[layer][slot].copy_(oracle[layer][slot].bfloat16().float())
                target = torch.stack(expected).bfloat16().float()
                actual = args["out"][:sum(sizes)].float()
                assert (actual - target).norm() / target.norm() < .012
                torch.testing.assert_close(actual, target, rtol=.04, atol=.04)
        lengths.fill_(1)
        flush = compile_forward(lambda: replayers[1].prepare(rows, lengths, width=1))
        flush()
        for layer, state in enumerate(states):
            for slot in rows.cpu().tolist():
                expected = oracle[layer][slot]
                assert (state[slot].float() - expected).norm() / expected.norm() < .012
        assert not pool.region("pending")[rows].any()


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires explicit GPU assignment via FLARE_RUN_CUDA_TESTS=1",
)
def test_mamba_materialize_emits_evict_first_ptx_parity_and_cudagraph():
    from hyperflare_recipes.components import mamba_speculation as ms

    device = torch.device("cuda:0")
    torch.manual_seed(663)
    layers, batch, heads, groups, dim, n_state, ring, count = 2, 1, 8, 2, 16, 16, 8, 3
    state_bytes = heads * dim * n_state * 2
    x_bytes = heads * ring * dim * 2
    b_bytes = groups * ring * n_state * 2
    dt_bytes = heads * ring * 4
    layer_bytes = state_bytes + x_bytes + b_bytes + dt_bytes
    ring_off = layers * layer_bytes
    count_off = ring_off + 4
    row_bytes = (count_off + 16 + 255) // 256 * 256
    backing = torch.zeros((3 * row_bytes,), dtype=torch.uint8, device=device)
    offsets = []
    for l in range(layers):
        lb = l * layer_bytes
        offsets.extend([lb, lb + state_bytes, lb + state_bytes + x_bytes, lb + state_bytes + x_bytes + b_bytes])
    offsets_t = torch.tensor(offsets, dtype=torch.int64, device=device)
    A = -torch.rand((layers * heads,), dtype=torch.float32, device=device) * 0.5
    rows_t = torch.tensor([1], dtype=torch.int32, device=device)
    lens_t = torch.tensor([1], dtype=torch.int32, device=device)
    base = row_bytes
    backing[base + ring_off : base + ring_off + 4].view(torch.int32).fill_(0)
    backing[base + count_off : base + count_off + 4].view(torch.int32).fill_(count)
    for l in range(layers):
        lb = base + l * layer_bytes
        backing[lb : lb + state_bytes].view(torch.bfloat16).uniform_(-0.5, 0.5)
        backing[lb + state_bytes : lb + state_bytes + x_bytes].view(torch.bfloat16).uniform_(-0.5, 0.5)
        backing[lb + state_bytes + x_bytes : lb + state_bytes + x_bytes + b_bytes].view(torch.bfloat16).uniform_(-0.5, 0.5)
        backing[lb + state_bytes + x_bytes + b_bytes : lb + layer_bytes].view(torch.float32).uniform_(0.01, 0.1)
    init_snapshot = backing.clone()
    block = 256
    grid = (layers, batch, (heads * dim * n_state + block - 1) // block)
    compiled = ms._materialize[grid](
        backing, offsets_t, A, rows_t, lens_t, row_bytes, ring_off, count_off, 0,
        heads, groups, dim, n_state, ring, block,
    )
    torch.cuda.synchronize()
    ptx = compiled.asm["ptx"]
    assert compiled.n_spills == 0
    assert any("evict_first" in line and "ld.global" in line for line in ptx.splitlines())
    assert any("evict_first" in line and "st.global" in line for line in ptx.splitlines())
    eager_result = backing.clone()

    # CUDAGraph replay must match eager bit-exactly.
    backing.copy_(init_snapshot)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ms._materialize[grid](
            backing, offsets_t, A, rows_t, lens_t, row_bytes, ring_off, count_off, 0,
            heads, groups, dim, n_state, ring, block,
        )
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(backing, eager_result)
