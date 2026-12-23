"""Host validation of interleaved-history storage and mutation dependencies."""

import pytest
import torch

from hyperflare_recipes.components.interleaved_history import validate_history


def operands():
    cache = torch.empty((2, 128, 576), dtype=torch.uint8)
    return [cache, torch.zeros(2, dtype=torch.int32), torch.zeros(1, dtype=torch.int64),
            torch.zeros(1, dtype=torch.int64), torch.empty((256, 576), dtype=torch.uint8),
            torch.zeros(16, dtype=torch.int64), torch.empty((4096, 576), dtype=torch.uint8),
            tuple(torch.zeros((1, 8), dtype=torch.bfloat16) for _ in range(4))]


def test_history_transfer_accepts_independent_caller_storage():
    values = operands()
    validate_history(*values)
    values[0] = values[0].view(torch.float8_e4m3fn)
    values[6] = values[6].view(torch.float8_e4m3fn)
    validate_history(*values)


def test_history_transfer_validates_worker_metadata_aliases():
    from ignition.preparation.forward_metadata import dumps, loads

    values = loads(dumps(operands()))
    validate_history(*values)
    assert all(value.fake_mode is not None for value in values[:7])
    values[4] = values[0].view(256, 576)
    with pytest.raises(ValueError, match="overlap"):
        validate_history(*values)


def test_history_transfer_rejects_misaligned_record_storage():
    values = operands()
    values[0] = torch.empty(values[0].numel() + 1, dtype=torch.uint8)[1:].view_as(values[0])
    with pytest.raises(ValueError, match="word-aligned"):
        validate_history(*values)


@pytest.mark.parametrize("field", [0, 4, 6, 7])
def test_history_transfer_rejects_aliases(field):
    values = operands()
    if field == 0:
        values[4] = values[0].view(256, 576)
    elif field == 4:
        values[4] = values[6][:256]
    elif field == 6:
        values[6] = values[4].expand(16, -1, -1).reshape(4096, 576)
        values[4] = values[6][:256]
    else:
        values[7] = (values[7][0],) * 4
    with pytest.raises(ValueError, match="overlap"):
        validate_history(*values)


@pytest.mark.parametrize("field,value", [(1, torch.zeros(1, dtype=torch.int32)),
    (2, torch.zeros(1, dtype=torch.int32)), (3, torch.zeros(2, dtype=torch.int64)),
    (5, torch.zeros((2, 8), dtype=torch.int64)), (7, (torch.zeros((1, 8)),) * 4)])
def test_history_transfer_rejects_invalid_metadata(field, value):
    values = operands()
    values[field] = value
    with pytest.raises((ValueError, TypeError)):
        validate_history(*values)


def test_dependent_gather_declares_slab_read_and_output_write():
    from hyperflare_recipes.components.peer_record_gather import _dependent_gather

    schema = _dependent_gather._opoverload._schema
    arguments = {argument.name: argument for argument in schema.arguments}
    assert arguments["output"].alias_info.is_write
    assert arguments["dependencies"].alias_info is None
    assert "Tensor" in str(arguments["dependencies"].type)


def test_paired_timing_uses_maximum_rank_and_preserves_pairing():
    from qualify.kimi_staged_prefill import summarize_pairs

    samples = [dict(seed=3, pair=0, path='direct', rank_ms=[1., 3.]),
               dict(seed=3, pair=0, path='staged', rank_ms=[2., 1.]),
               dict(seed=7, pair=0, path='staged', rank_ms=[5., 4.]),
               dict(seed=7, pair=0, path='direct', rank_ms=[6., 2.])]
    result = summarize_pairs(samples)
    assert result['pairs'] == 2
    assert result['direct_mean_ms'] == 4.5
    assert result['staged_mean_ms'] == 3.5
    assert result['paired_difference_mean_ms'] == -1
    with pytest.raises(ValueError, match='complete'):
        summarize_pairs(samples[:-1])
    with pytest.raises(ValueError, match='duplicate'):
        summarize_pairs([*samples, samples[0]])


def test_unpack_kernels_sm120_ptx_emit_evict_first():
    import os
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as triton_compile
    from hyperflare_recipes.components import interleaved_history as ih

    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("SM120 PTX compilation check requires Triton JIT compiler")

    target = GPUTarget("cuda", 120, 32)
    specs = [
        (
            ih._unpack,
            {"Addresses": "*i64", "End": "*i64", "Ready": "*bf16", "Output": "*i32", "Signal": "*bf16"},
            {"WORLD": 2, "MAXIMUM": 65536, "WORDS": 144, "BLOCK": 256},
        ),
        (
            ih._unpack_direct_or_mrd,
            {"Stage": "*i32", "Addresses": "*i64", "End": "*i64", "Rank": "*i64", "Ready": "*bf16", "Output": "*i32", "Signal": "*bf16"},
            {"WORLD": 4, "MAXIMUM": 65536, "FAST_LIMIT": 16384, "SLOT_ROWS": 4096, "WORDS": 144, "BLOCK": 256},
        ),
        (
            ih._twohop_hop2_or_unpack,
            {"Stage": "*i32", "Addresses": "*i64", "End": "*i64", "Rank": "*i64", "Ready": "*bf16", "Output": "*i32", "Signal": "*bf16"},
            {"WORLD": 8, "ISLANDS": 2, "MAXIMUM": 65536, "FAST_LIMIT": 16384, "SLOT_ROWS": 2048, "WORDS": 144, "BLOCK": 256},
        ),
        (
            ih._twohop_unpack_tail,
            {"Stage": "*i32", "End": "*i64", "Rank": "*i64", "Ready": "*bf16", "Output": "*i32", "Signal": "*bf16"},
            {"WORLD": 8, "ISLANDS": 2, "MAXIMUM": 65536, "FAST_LIMIT": 16384, "SLOT_ROWS": 2048, "WORDS": 144, "BLOCK": 256},
        ),
    ]
    for fn, sig, consts in specs:
        compiled = triton_compile(
            ASTSource(fn=fn, signature=sig, constexprs=consts),
            target=target,
            options={"num_warps": 4},
        )
        ptx = compiled.asm["ptx"]
        assert any("evict_first" in line and "ld.global" in line for line in ptx.splitlines()), fn.__name__
