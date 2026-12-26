# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU checks for the Triton LoRA projection kernels.

Numerical checks execute the kernels with the Triton interpreter in a child process,
because ``TRITON_INTERPRET`` is read when ``triton.jit`` decorates a kernel. The other
checks compile SM120 cubins offline, run Inductor mutation analysis on traced launches
and check the static launch geometry.
"""

import itertools
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

_INTERPRETER_GROUPS = ("sweep", "disabled_rows", "split_k", "grouped")
# Ranks, row counts, input widths and output widths exercised by the interpreter sweep.
_RANKS = (1, 7, 16, 17, 32)
_ROWS = (1, 3, 8, 19, 40)
_INPUTS = (129, 4096)
_OUTPUTS = (257, 512)
_NAN_BF16 = 0x7FC1
_NAN_FP32 = 0x7FC00001


@pytest.mark.parametrize("group", _INTERPRETER_GROUPS)
def test_lora_kernels_cpu_interpreter(group):
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), group],
        env=dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES=""),
        check=False,
        text=True,
        capture_output=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_decode_geometry_splits_reduction():
    from hyperflare_recipes.components.lora import (
        MAX_LORA_GROUP_RANK,
        lora_launch_geometry,
    )

    for rows in range(1, 9):
        for rank_total in (1, 32, MAX_LORA_GROUP_RANK):
            geometry = lora_launch_geometry(rows, 4096, rank_total)
            assert geometry.tiles_m == 1
            assert geometry.split_k > 1
            assert geometry.down_ctas >= 8
    assert lora_launch_geometry(4096, 4096, 32).split_k == 1
    assert lora_launch_geometry(4096, 16384, 96).split_k == 1


@pytest.mark.parametrize("rows", (1, 3, 8, 16, 17, 40, 100, 512, 4096))
@pytest.mark.parametrize("inputs", (1, 63, 64, 65, 129, 1536, 4096, 4097, 16384))
def test_geometry_splits_cover_every_input_column(rows, inputs):
    from hyperflare_recipes.components.lora import lora_launch_geometry

    geometry = lora_launch_geometry(rows, inputs, 17)
    span = geometry.blocks_per_split * geometry.block_k
    # Every split starts inside the input and the splits together cover it.
    assert (geometry.split_k - 1) * span < inputs <= geometry.split_k * span
    assert geometry.block_r == 32


def test_group_rejects_rank_overflow_before_launch():
    from hyperflare_recipes.components.lora import apply_lora_group_cuda_

    x = torch.zeros(2, 64)
    outs = [torch.zeros(2, 8) for _ in range(4)]
    bs = [torch.zeros(8, 32) for _ in range(4)]
    with pytest.raises(ValueError, match="sum of at most 96"):
        apply_lora_group_cuda_(outs, x, torch.zeros(128, 64), bs, torch.zeros(2, 1))
    assert all(not out.any() for out in outs)
    with pytest.raises(ValueError, match="a_cat"):
        apply_lora_group_cuda_(
            outs[:3], x, torch.zeros(95, 64), bs[:3], torch.zeros(2, 1)
        )


def _mutations(monkeypatch, fn):
    import triton
    from triton.backends.compiler import GPUTarget

    from tests.components._triton_test_support import traced_mutated_tensors

    # TTIR analysis needs a compilation target but never launches the kernels.
    target = GPUTarget("cuda", 120, 32)
    monkeypatch.setattr(
        triton.runtime.driver,
        "_active",
        SimpleNamespace(get_current_target=lambda: target),
    )
    return traced_mutated_tensors(fn)


@pytest.mark.parametrize("rows", (3, 19, 4096))
def test_single_lora_inductor_mutations(monkeypatch, rows):
    from hyperflare_recipes.components.lora import apply_lora_cuda_

    wide = torch.empty(rows, 512, dtype=torch.bfloat16)
    x = torch.empty(rows, 4096, dtype=torch.bfloat16)
    a, b, scale = (
        torch.empty(17, 4096, dtype=torch.bfloat16),
        torch.empty(257, 17),
        torch.empty(rows, 1),
    )
    mutated = _mutations(
        monkeypatch, lambda: apply_lora_cuda_(wide[:, 128:385], x, a, b, scale)
    )
    assert mutated == [{"Partials"}, {"Out"}]


def test_grouped_lora_inductor_mutations(monkeypatch):
    from hyperflare_recipes.components.lora import apply_lora_group_cuda_

    qkv = torch.empty(8, 3 * 256, dtype=torch.bfloat16)
    x = torch.empty(8, 4096, dtype=torch.bfloat16)
    ranks = (32, 7, 16)
    a_cat = torch.empty(sum(ranks), 4096, dtype=torch.bfloat16)
    bs = [torch.empty(256, rank, dtype=torch.bfloat16) for rank in ranks]
    outs = [qkv[:, index * 256 : (index + 1) * 256] for index in range(3)]
    mutated = _mutations(
        monkeypatch,
        lambda: apply_lora_group_cuda_(outs, x, a_cat, bs, torch.empty(8, 1)),
    )
    assert mutated == [{"Partials"}, {"Out"}, {"Out"}, {"Out"}]


# Projection shapes (input width, output width, rank) of the steering and attention adapters.
_SM120_SHAPES = (
    (4096, 8192, 1),
    (4096, 4096, 2),
    (4096, 2048, 3),
    (8192, 4096, 4),
    (2048, 4096, 8),
    (1536, 16384, 16),
    (1536, 8192, 17),
    (1536, 4096, 32),
    (4096, 512, 32),
    (16384, 4096, 32),
    (129, 257, 7),
)
# Query, key and value adapters sharing one down launch.
_SM120_GROUPS = ((4096, 4096, (16, 16, 16)), (4096, 4096, (32, 32, 32)))
# One decode row count, whose reduction is split, and one prefill row count, whose reduction is not.
_SM120_ROWS = (1, 4096)


def _sm120_sources(factor, shapes, groups):
    import triton
    from triton.compiler import ASTSource

    from hyperflare_recipes.components.lora import (
        _lora_down_kernel,
        _lora_up_kernel,
        lora_launch_geometry,
    )

    down_signature = {
        "X": "*bf16",
        "A": factor,
        "Scale": "*fp32",
        "Partials": "*fp32",
        "stride_x": "i32",
        "stride_a": "i32",
        "stride_scale": "i32",
        "M": "i32",
    }
    up_signature = {
        "Out": "*bf16",
        "Partials": "*fp32",
        "B": factor,
        "Scale": "*fp32",
        "stride_out": "i32",
        "stride_b": "i32",
        "stride_scale": "i32",
        "r_offset": "i32",
        "M": "i32",
    }
    specs = set()
    for (inputs, outputs, ranks), rows in itertools.product(
        [(k, n, (r,)) for k, n, r in shapes] + list(groups), _SM120_ROWS
    ):
        total = sum(ranks)
        geometry = lora_launch_geometry(rows, inputs, total)
        tile = (
            ("SPLIT_K", geometry.split_k),
            ("BLOCK_M", geometry.block_m),
        )
        specs.add(
            (
                "down",
                tile
                + (
                    ("K", inputs),
                    ("R", total),
                    ("BLOCKS_PER_SPLIT", geometry.blocks_per_split),
                    ("BLOCK_R", geometry.block_r),
                    ("BLOCK_K", geometry.block_k),
                ),
            )
        )
        for rank in ranks:
            block_r = max(16, triton.next_power_of_2(rank))
            specs.add(
                (
                    "up",
                    tile
                    + (
                        ("N", outputs),
                        ("R", rank),
                        ("R_TOTAL", total),
                        ("BLOCK_R", block_r),
                        ("BLOCK_N", 64),
                    ),
                )
            )
    for kind, constexprs in sorted(specs):
        fn, signature = (
            (_lora_down_kernel, down_signature)
            if kind == "down"
            else (_lora_up_kernel, up_signature)
        )
        yield (
            dict(constexprs),
            ASTSource(fn=fn, signature=signature, constexprs=dict(constexprs)),
        )


@pytest.mark.parametrize("factor", ("*bf16", "*fp32"))
def test_lora_sm120_cubins(factor):
    import triton
    from triton.backends.compiler import GPUTarget

    sources = list(_sm120_sources(factor, _SM120_SHAPES, _SM120_GROUPS))
    split = {constexprs["SPLIT_K"] for constexprs, _ in sources}
    assert 1 in split and max(split) > 1
    for _, source in sources:
        compiled = triton.compile(
            source, target=GPUTarget("cuda", 120, 32), options={"num_warps": 4}
        )
        assert compiled.asm["cubin"].startswith(b"\x7fELF")
        # The dots run on BF16 Tensor Cores with FP32 accumulation.
        assert (
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32" in compiled.asm["ptx"]
        )


# Interpreter child process.


def _decode_interpreter_bf16_dots():
    """Decode BF16 ``tl.dot`` operands in the Triton interpreter.

    The interpreter stores BF16 values as raw ``uint16`` and its ``create_dot`` multiplies
    those integers. Decoding them to FP32 is exact, so the interpreted dot matches the
    BF16 Tensor Core product with FP32 accumulation up to summation order. Conversions to
    BF16 inside the kernels still run through the interpreter's own rounding.
    """
    import numpy as np
    import triton.language as tl
    from triton.runtime import interpreter

    create_dot = interpreter.InterpreterBuilder.create_dot

    def decode(handle):
        if handle.dtype.scalar != tl.bfloat16:
            return handle
        return interpreter.TensorHandle(
            (handle.data.astype(np.uint32) << 16).view(np.float32), tl.float32
        )

    def decoded_dot(self, a, b, d, *args):
        return create_dot(self, decode(a), decode(b), d, *args)

    interpreter.InterpreterBuilder.create_dot = decoded_dot


def _bits(tensor):
    return tensor.view({torch.float32: torch.int32}.get(tensor.dtype, torch.int16))


def _inputs(rows, inputs, outputs, rank, *, x_dtype, factor_dtype, seed):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, inputs, generator=gen).to(x_dtype)
    a = (torch.randn(rank, inputs, generator=gen) / inputs**0.5).to(factor_dtype)
    b = (torch.randn(outputs, rank, generator=gen) / rank**0.5).to(factor_dtype)
    scale = torch.rand(rows, 1, generator=gen) * 1.5 + 0.25
    return x, a, b, scale


def _output(rows, outputs, dtype, *, strided, seed):
    """Return a projection output, optionally a column slice of a wider buffer, and its owner."""
    gen = torch.Generator().manual_seed(seed)
    if not strided:
        out = torch.randn(rows, outputs, generator=gen).to(dtype)
        return out, out
    wide = torch.randn(rows, outputs + 96, generator=gen).to(dtype)
    return wide[:, 32 : 32 + outputs], wide


def _check(updated, original, x, a, b, scale, label):
    """Compare enabled rows with an FP32 reference and disabled rows bitwise."""
    delta = scale * ((x.float() @ a.float().T) @ b.float().T)
    expected = original.float() + delta
    active = scale[:, 0] != 0.0
    assert torch.equal(_bits(updated[~active]), _bits(original[~active])), label
    if active.any():
        error = (updated[active].float() - expected[active]).abs()
        bound = 2e-2 * expected[active].abs() + 2e-2 * delta[active].abs().max()
        assert bool((error <= bound).all()), (
            f"{label}: error {float((error - bound).max())} above bound"
        )


def _check_owner(wide, before, out_slice_columns, label):
    outside = torch.ones(wide.shape[1], dtype=torch.bool)
    outside[out_slice_columns] = False
    assert torch.equal(_bits(wide[:, outside]), _bits(before[:, outside])), label


def _run_sweep():
    """Cover every listed rank, row count, width and dtype.

    Each (rank, row count) pair runs once; the 16 combinations of input width, output
    width, base dtype and factor dtype rotate across those 25 cases so every combination
    occurs at least once. Every second case writes a column slice of a wider buffer.
    """
    from hyperflare_recipes.components.lora import apply_lora_cuda_

    combos = list(
        itertools.product(
            _INPUTS,
            _OUTPUTS,
            (torch.bfloat16, torch.float32),
            (torch.bfloat16, torch.float32),
        )
    )
    for index, (rank, rows) in enumerate(itertools.product(_RANKS, _ROWS)):
        inputs, outputs, base_dtype, factor_dtype = combos[index % len(combos)]
        x, a, b, scale = _inputs(
            rows,
            inputs,
            outputs,
            rank,
            x_dtype=base_dtype,
            factor_dtype=factor_dtype,
            seed=index,
        )
        if rows > 1:
            scale[1] = 0.0
        out, owner = _output(
            rows, outputs, base_dtype, strided=index % 2 == 1, seed=100 + index
        )
        original, owner_before = out.clone(), owner.clone()
        apply_lora_cuda_(out, x, a, b, scale)
        label = f"rank={rank} rows={rows} K={inputs} N={outputs} base={base_dtype} factors={factor_dtype}"
        _check(out, original, x, a, b, scale, label)
        if owner is not out:
            _check_owner(owner, owner_before, slice(32, 32 + outputs), label)
    # FP16 factors with an FP16 base and FP32 activations.
    x, a, b, scale = _inputs(
        19, 129, 257, 17, x_dtype=torch.float32, factor_dtype=torch.float16, seed=50
    )
    out, _ = _output(19, 257, torch.float16, strided=False, seed=51)
    original = out.clone()
    apply_lora_cuda_(out, x, a, b, scale)
    _check(out, original, x, a, b, scale, "fp16 factors")


def _run_disabled_rows():
    """Leave disabled rows bitwise intact in mixed and all-disabled tiles of one launch.

    Rows 16..31 form an all-disabled tile; tiles 0 and 2 mix enabled and disabled rows.
    Disabled outputs hold NaN payloads and negative zero; disabled activations hold NaN
    and infinity, which must not reach enabled rows.
    """
    from hyperflare_recipes.components.lora import (
        apply_lora_cuda_,
        lora_launch_geometry,
    )

    rows, outputs, rank = 40, 257, 17
    for inputs, base_dtype, factor_dtype in (
        (129, torch.bfloat16, torch.bfloat16),
        (4096, torch.bfloat16, torch.float32),
        (4096, torch.float32, torch.bfloat16),
        (129, torch.float32, torch.float32),
    ):
        label = f"K={inputs} base={base_dtype} factors={factor_dtype}"
        x, a, b, scale = _inputs(
            rows,
            inputs,
            outputs,
            rank,
            x_dtype=base_dtype,
            factor_dtype=factor_dtype,
            seed=7,
        )
        disabled = torch.zeros(rows, dtype=torch.bool)
        disabled[[0, 3, 5, 32, 39]] = True
        disabled[16:32] = True
        scale[disabled] = 0.0
        x[disabled.nonzero()[::2, 0]] = float("nan")
        x[disabled.nonzero()[1::2, 0]] = float("inf")
        out, owner = _output(rows, outputs, base_dtype, strided=True, seed=8)
        bits = _bits(out)
        nan = _NAN_FP32 if base_dtype == torch.float32 else _NAN_BF16
        negative_zero = -(2**31) if base_dtype == torch.float32 else -(2**15)
        for row in disabled.nonzero()[:, 0]:
            bits[row, 0::2] = nan
            bits[row, 1::2] = negative_zero
        original, owner_before = out.clone(), owner.clone()
        split_k = lora_launch_geometry(rows, inputs, rank).split_k
        partials = torch.full((split_k, rows, rank), torch.nan)
        apply_lora_cuda_(out, x, a, b, scale, partials=partials)
        _check(out, original, x, a, b, scale, label)
        _check_owner(owner, owner_before, slice(32, 32 + outputs), label)
        assert (split_k > 1) == (inputs == 4096), label
        assert partials[:, 16:32].isnan().all() and partials[:, ~disabled].isfinite().all()
    # A launch whose every tile is disabled leaves the output bitwise intact.
    x, a, b, _ = _inputs(
        rows,
        4096,
        outputs,
        rank,
        x_dtype=torch.bfloat16,
        factor_dtype=torch.bfloat16,
        seed=9,
    )
    out, _ = _output(rows, outputs, torch.bfloat16, strided=False, seed=10)
    _bits(out)[::3] = _NAN_BF16
    original = out.clone()
    apply_lora_cuda_(out, x, a, b, torch.zeros(rows, 1))
    assert torch.equal(_bits(out), _bits(original))


def _run_split_k():
    """Split reductions match the unsplit reduction and repeat bitwise."""
    from hyperflare_recipes.components import lora

    for rows, inputs, outputs, rank in (
        (1, 4096, 512, 32),
        (3, 4096, 257, 7),
        (8, 4096, 512, 16),
        (19, 4096, 257, 17),
        (40, 4096, 512, 1),
        (3, 1536, 257, 17),
    ):
        label = f"rows={rows} K={inputs} N={outputs} R={rank}"
        x, a, b, scale = _inputs(
            rows,
            inputs,
            outputs,
            rank,
            x_dtype=torch.bfloat16,
            factor_dtype=torch.bfloat16,
            seed=rows,
        )
        base, _ = _output(rows, outputs, torch.bfloat16, strided=False, seed=rows + 1)
        assert lora.lora_launch_geometry(rows, inputs, rank).split_k > 1, label
        split_out, repeat_out = base.clone(), base.clone()
        lora.apply_lora_cuda_(split_out, x, a, b, scale)
        lora.apply_lora_cuda_(repeat_out, x, a, b, scale)
        assert torch.equal(_bits(split_out), _bits(repeat_out)), label
        target = lora._DOWN_CTA_TARGET
        lora._DOWN_CTA_TARGET = 1
        try:
            assert lora.lora_launch_geometry(rows, inputs, rank).split_k == 1
            whole_out = base.clone()
            lora.apply_lora_cuda_(whole_out, x, a, b, scale)
        finally:
            lora._DOWN_CTA_TARGET = target
        _check(split_out, base, x, a, b, scale, label)
        _check(whole_out, base, x, a, b, scale, label)
        delta = (split_out.float() - base.float()).abs().max()
        assert float(
            (split_out.float() - whole_out.float()).abs().max()
        ) <= 2e-2 * float(delta), label


def _run_grouped():
    """One grouped launch matches three single-projection launches on query/key/value slices."""
    from hyperflare_recipes.components.lora import (
        apply_lora_cuda_,
        apply_lora_group_cuda_,
    )

    for rows, inputs, width, ranks, factor_dtype in (
        (3, 4096, 256, (32, 32, 32), torch.bfloat16),
        (19, 4096, 257, (7, 16, 17), torch.float32),
        (40, 129, 512, (1, 32, 16), torch.bfloat16),
    ):
        label = f"rows={rows} K={inputs} N={width} ranks={ranks}"
        gen = torch.Generator().manual_seed(rows)
        x = torch.randn(rows, inputs, generator=gen).to(torch.bfloat16)
        a_parts = [
            (torch.randn(rank, inputs, generator=gen) / inputs**0.5).to(factor_dtype)
            for rank in ranks
        ]
        bs = [
            (torch.randn(width, rank, generator=gen) / rank**0.5).to(factor_dtype)
            for rank in ranks
        ]
        scale = torch.rand(rows, 1, generator=gen) + 0.5
        scale[rows // 2] = 0.0
        qkv = torch.randn(rows, 3 * width + 64, generator=gen).to(torch.bfloat16)
        grouped, separate = qkv.clone(), qkv.clone()
        apply_lora_group_cuda_(
            [grouped[:, i * width : (i + 1) * width] for i in range(3)],
            x,
            torch.cat(a_parts),
            bs,
            scale,
        )
        for index, (a, b) in enumerate(zip(a_parts, bs, strict=True)):
            apply_lora_cuda_(
                separate[:, index * width : (index + 1) * width], x, a, b, scale
            )
        assert torch.equal(
            _bits(grouped[:, 3 * width :]), _bits(qkv[:, 3 * width :])
        ), label
        for index, (a, b) in enumerate(zip(a_parts, bs, strict=True)):
            columns = slice(index * width, (index + 1) * width)
            _check(
                grouped[:, columns],
                qkv[:, columns],
                x,
                a,
                b,
                scale,
                f"{label} projection {index}",
            )
            delta = (separate[:, columns].float() - qkv[:, columns].float()).abs().max()
            difference = (
                (grouped[:, columns].float() - separate[:, columns].float()).abs().max()
            )
            assert float(difference) <= 2e-2 * float(delta), label


if __name__ == "__main__":
    _decode_interpreter_bf16_dots()
    {
        "sweep": _run_sweep,
        "disabled_rows": _run_disabled_rows,
        "split_k": _run_split_k,
        "grouped": _run_grouped,
    }[sys.argv[1]]()
