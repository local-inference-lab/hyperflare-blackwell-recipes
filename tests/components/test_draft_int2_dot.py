# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Arithmetic and code generation of tensor-core INT2 draft experts."""

import inspect
import os
import re
import struct
import subprocess
import sys

import pytest
import torch

from hyperflare_recipes.components.draft_int2 import Int2Experts, Int2Projection, PreparedInt2Experts


def _bf16(x):
    return struct.unpack("<I", struct.pack("<f", x))[0] >> 16


def test_pair_selection_covers_every_code_and_level():
    # Evaluate the byte permutations written in the kernel for all inputs.
    from hyperflare_recipes.components import draft_int2, draft_int2_dot as grouped

    source = inspect.getsource(grouped._select_pair.fn)
    steps = re.findall(r"prmt\.b32 (\w+), (\S+), (\S+), (\S+);", source)
    assert len(steps) == 2 and re.search(r"mov\.b32 \{\$0, \$1\}, r;", source)

    def prmt(a, b, c):
        data = (a | b << 32).to_bytes(8, "little")
        assert not any(c >> 4 * i & 8 for i in range(4))
        return int.from_bytes(bytes(data[c >> 4 * i & 7] for i in range(4)), "little")

    for ternary in (False, True):
        values = (-1, 0, 0, 1) if ternary else (-3, -1, 1, 3)
        for level in range(16):
            inner, outer = (0, level) if ternary else (level, 3 * level)
            positive = _bf16(inner) | _bf16(outer) << 16
            for pair in range(16):
                regs = {"0": 0, "$2": pair & 3 | pair << 2 & 48, "$3": positive, "$4": positive ^ 0x80008000}
                for dest, *args in steps:
                    regs[dest] = prmt(*(int(a, 16) if a.startswith("0x") else regs[a] for a in args))
                for half, code in ((regs["r"] & 0xffff, pair & 3), (regs["r"] >> 16, pair >> 2)):
                    decoded, = struct.unpack("<f", struct.pack("<I", half << 16))
                    assert decoded == values[code] * level


def _experts(count, hidden, intermediate, device="cpu", seed=0):
    rng = torch.Generator().manual_seed(seed)

    def projection(n, k):
        steps = torch.rand(count, n, generator=rng) * 2e-3 + 1e-4
        steps[:, ::3].neg_()
        steps[:, 5] = 0
        return Int2Projection(
            torch.randint(256, (count, n, k // 4), dtype=torch.uint8, generator=rng).to(device),
            torch.randint(256, (count, n, k // 64), dtype=torch.uint8, generator=rng).to(device),
            steps.to(device))

    return Int2Experts(projection(2 * intermediate, hidden), projection(hidden, intermediate), 10.)


def _dense(p):
    codes = torch.stack([(p.values >> i) & 3 for i in (0, 2, 4, 6)], -1).flatten(-2)
    levels = torch.stack((p.groups & 15, p.groups >> 4), -1).flatten(-2).repeat_interleave(32, -1)
    ternary = torch.tensor([-1., 0., 0., 1.], device=codes.device)[codes.long()]
    q = torch.where(p.steps[..., None] < 0, ternary, 2 * codes.float() - 3)
    return (q * levels).double() * p.steps.abs()[..., None].double()


def _reference(x, experts, ids, weights, live):
    gate_up, down = _dense(experts.gate_up), _dense(experts.down)
    out = torch.zeros(x.shape, dtype=torch.float64, device=x.device)
    for row in range(live):
        for expert, weight in zip(ids[row].tolist(), weights[row].tolist(), strict=True):
            if 0 <= expert < len(gate_up):
                gate, up = (gate_up[expert] @ x[row].double()).chunk(2)
                hidden = torch.nn.functional.silu(gate.clamp_max(10)) * up.clamp(-10, 10)
                out[row] += weight * (down[expert] @ hidden)
    return out


def _routes(rows, count, seed=1):
    # Crowd most routes onto few experts so that groups exceed eight members.
    rng = torch.Generator().manual_seed(seed)
    ids = torch.stack([torch.randperm(count, generator=rng)[:3] for _ in range(rows)]).to(torch.int32)
    ids[: rows - 2, 0] = 1
    ids[1, 2] = -1
    weights = torch.rand(rows, 3, generator=rng) + .1
    return ids, weights


def test_interpreted_projection():
    pytest.importorskip("triton")
    subprocess.run([sys.executable, __file__], env={**os.environ, "TRITON_INTERPRET": "1"}, check=True)


def _interpret():
    import triton.language as tl
    from triton.runtime import interpreter
    from hyperflare_recipes.components import draft_int2, draft_int2_dot as grouped

    # The interpreter has no assembler. Select the same values with masks;
    # the permutation itself is covered for every input above.
    def select(codes, positive, negative):
        def value(code):
            bits = tl.where(code < 2, negative, positive)
            bits = tl.where((code == 0) | (code == 3), bits & -65536, bits << 16)
            return bits.to(tl.float32, bitcast=True).to(tl.bfloat16)

        return value(codes & 3), value((codes >> 4) & 3)

    grouped._select_pair.fn.__globals__["_select_pair"] = select
    # Its matrix product multiplies BF16 bit patterns. Widen the operands first.
    builder, dot = interpreter.InterpreterBuilder, interpreter.InterpreterBuilder.create_dot
    builder.create_dot = lambda self, a, b, *args: dot(
        self, *(self.cast_impl(t, tl.float32) if t.dtype.scalar == tl.bfloat16 else t for t in (a, b)), *args)
    count, hidden, intermediate, rows = 5, 256, 128, 14
    experts = _experts(count, hidden, intermediate)
    ids, weights = _routes(rows, count)
    x = torch.randn(rows, hidden, generator=torch.Generator().manual_seed(2)).bfloat16()
    routes = ids.numel()
    for limit in (rows, rows - 3, 1, 0):
        live = torch.tensor([limit], dtype=torch.int32)
        members = torch.full((routes, 8), 99, dtype=torch.int32)
        draft_int2._group_routes[(routes,)](ids, live, members, count, 3, routes, 64, 8)
        expected = torch.full_like(members, -1)
        for expert in range(count):
            used = [i for i, e in enumerate(ids.flatten().tolist()) if e == expert and i // 3 < limit]
            for start in range(0, len(used), 8):
                part = used[start:start + 8]
                expected[part[0], :len(part)] = torch.tensor(part)
        assert torch.equal(members, expected)
        middle = torch.full((2, routes, intermediate), float("nan"), dtype=torch.bfloat16)
        parts = torch.full((routes, hidden), float("nan"))
        out = torch.full((rows, hidden), float("nan"), dtype=torch.bfloat16)
        gu, dn = experts.gate_up, experts.down
        grouped._dot_gate_up[(intermediate // 16, routes)](
            x, gu.values.view(torch.int32), gu.groups.view(torch.int16), gu.steps, ids, members, middle,
            3, intermediate, hidden, 10., routes * intermediate, 16, 128, 8)
        grouped._dot_down[(hidden // 16, routes)](
            middle, dn.values.view(torch.int32), dn.groups.view(torch.int16), dn.steps, ids, members, parts,
            hidden, intermediate, routes * intermediate, 16, 128, 8)
        draft_int2._reduce_weighted[(hidden // 128, rows)](parts, ids, weights, live, out, count, 3, hidden, 128)
        reference = _reference(x, experts, ids, weights, limit)
        scale = float(reference.abs().max())
        used = (ids >= 0) & (torch.arange(rows)[:, None] < limit)
        exact = (parts.view(rows, 3, hidden).double().nan_to_num() * (weights * used)[..., None]).sum(1)
        torch.testing.assert_close(exact, reference, rtol=0, atol=scale * 2e-5)
        # The interpreter truncates to BF16 where the device rounds.
        torch.testing.assert_close(out.double(), reference, rtol=2**-7, atol=scale * 2e-5)
        assert torch.count_nonzero(out[limit:]) == 0


def test_option_reaches_the_draft_graph_only():
    from dataclasses import replace

    from ignition.cli import parse_args, preparation
    from ignition.parameters import ParameterContext
    from ignition.planning import UsageError
    from hyperflare_recipes.recipes import recipes, resolve
    from hyperflare_recipes.recipes.deepseek41.bootstrap import build_forward_namespace

    alias, flag, field = "deepseek-v4.1-flash-1214", "--draft-int2-tensor-cores", "draft_int2_tensor_cores"
    model = resolve(alias)
    base = ["export", alias, "--enable-offload", "--offload-only", "--offload-predictor", "none",
            "--draft-quantization", "int2"]
    plain, params = (preparation.resolve_parameters(model, parse_args(a, recipes=recipes())) for a in (base, [*base, flag]))
    ctx = ParameterContext(recipe=model.recipe, checkpoint=model.checkpoint, command="export", world_size=1,
                           root=params, defaults=model.recipe.parameters)
    params.validate(ctx)
    assert not getattr(plain, field) and flag in params.reproduction_args(ctx)
    entries = {k: v for k, _, v in params.manifest_parameters(ctx)}
    assert getattr(ctx.defaults.from_manifest(entries), field)
    off, on = (p.resolve_policy(world_size=1, trellismx=True) for p in (plain, params))
    assert not getattr(off.decode, field) and getattr(on.decode, field)
    before, after = build_forward_namespace(None, off), build_forward_namespace(None, on)
    assert after == {**before, field: True}
    assert off.draft_weight_layout_fingerprint() == on.draft_weight_layout_fingerprint()
    assert off.target_weight_layout_fingerprint() == on.target_weight_layout_fingerprint()
    invalid = replace(params, draft_expert_quantization=None)
    with pytest.raises(UsageError, match=flag):
        invalid.validate(replace(ctx, root=invalid))


@pytest.mark.parametrize("world", [1, 2])
@pytest.mark.parametrize("name", ["_dot_gate_up", "_dot_down"])
def test_sm120_code(world, name):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as triton_compile
    from hyperflare_recipes.components import draft_int2, draft_int2_dot as grouped

    hidden, inner, routes = 5120, 2304 // world, 84
    types, constants, warps = {
        "_dot_gate_up": (["*bf16", "*i32", "*i16", "*fp32", "*i32", "*i32", "*bf16"], dict(
            TOP_K=3, N=inner, K=hidden, LIMIT=10., PLANE=routes * inner, M=16, S=128, G=8), 1),
        "_dot_down": (["*bf16", "*i32", "*i16", "*fp32", "*i32", "*i32", "*fp32"], dict(
            N=hidden, K=inner, PLANE=routes * inner, M=16, S=128, G=8), 1),
    }[name]
    fn = getattr(grouped, name)
    kernel = triton_compile(
        ASTSource(fn=fn, signature=dict(zip(fn.arg_names, types + ["constexpr"] * len(constants), strict=True)),
                  constexprs=constants, attrs={(i,): [["tt.divisibility", 16]] for i in range(len(types))}),
        target=GPUTarget("cuda", 120, 32), options={"num_warps": warps})
    assert kernel.asm["cubin"]
    if name in ("_dot_gate_up", "_dot_down"):
        assert "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32" in kernel.asm["ptx"]


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires an assigned SM120")
@pytest.mark.parametrize("inner", [2304, 1152])
@pytest.mark.parametrize("rows", [7, 28, 112])
def test_grouped_graph(inner, rows):
    count, hidden = 100, 5120
    experts = _experts(count, hidden, inner, "cuda")
    ids, weights = (t.cuda() for t in _routes(rows, count))
    x = torch.randn(rows, hidden, generator=torch.Generator().manual_seed(3)).bfloat16().cuda()
    live = torch.tensor([rows], dtype=torch.int32, device="cuda")
    scalar = PreparedInt2Experts(x, experts, ids, weights, x)
    grouped = PreparedInt2Experts(x, experts, ids, weights, x, tensor_cores=True)
    grouped(x, ids, weights, num_valid_tokens=live)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = grouped(x, ids, weights, num_valid_tokens=live)
    for limit in (rows, rows // 2, 0, rows):
        live.fill_(limit)
        out.fill_(float("nan"))
        graph.replay()
        reference = _reference(x, experts, ids, weights, limit)
        scale = float(reference.abs().max())
        torch.testing.assert_close(out.double(), reference, rtol=2**-8, atol=scale * 2e-5)
        torch.testing.assert_close(out, scalar(x, ids, weights, num_valid_tokens=live), rtol=2**-7, atol=scale * 2e-5)
        assert torch.count_nonzero(out[limit:]) == 0


if __name__ == "__main__":
    _interpret()
