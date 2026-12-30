# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Bit and storage contracts for steering an exclusively owned prefill projection."""

import pytest
import torch

from hyperflare_recipes.components.steering import project_subspace_steering, steering_output_overlaps
from hyperflare_recipes.recipes.deepseek41.steering import LayerSteering, steer_attention, steer_shared_expert


def _inputs(rows, hidden):
    g = torch.Generator().manual_seed(41)
    x = torch.randn(rows, hidden, generator=g, dtype=torch.bfloat16)
    direction = torch.nn.functional.normalize(torch.randn(hidden, generator=g), dim=0)
    layer = LayerSteering(torch.tensor([1.75]), direction, torch.randn(hidden, generator=g))
    return x, layer


@pytest.mark.parametrize("steer", [steer_attention, steer_shared_expert])
@pytest.mark.parametrize("scales", [[0.0, -0.0], [1.0], [0.0, 0.25, -0.0, 1.0, 0.5], []])
def test_owned_projection_matches_default_bits(steer, scales):
    x, layer = _inputs(len(scales), 5120)
    x[:, 0] = -0.0
    scale = torch.tensor(scales).reshape(-1, 1)
    original = x.clone()
    expected = steer(x, layer, scale)
    assert not torch._C._overlaps(expected, x)
    assert torch.equal(x.view(torch.int16), original.view(torch.int16))
    assert steer(x, layer, scale, inplace=True) is x
    assert torch.isfinite(x).all()
    assert torch.equal(x.view(torch.int16), expected.view(torch.int16))
    inactive = scale[:, 0] == 0
    assert torch.equal(x[inactive].view(torch.int16), original[inactive].view(torch.int16))


@pytest.mark.parametrize("strength", [0.0, 1.25, torch.tensor([1.25])])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_strided_scales_rank_two_and_gain_only(strength, dtype):
    x, layer = _inputs(7, 1031)
    x = x.to(dtype)
    basis = torch.stack((layer.direction, layer.direction.roll(1)))
    scales = torch.tensor([0.0, 0.5, -0.0, 0.25, 1.0, 0.75, 0.0])
    scale = torch.stack((scales, 1 - scales), dim=1)[:, :1]
    args = (x, basis, strength, scale)
    expected = project_subspace_steering(*args, gain_delta=layer.attention_gain_delta)
    assert project_subspace_steering(*args, gain_delta=layer.attention_gain_delta, inplace=True) is x
    assert torch.equal(x.view(torch.uint8), expected.view(torch.uint8))
    assert project_subspace_steering(x, basis, 0.0, scale, inplace=True) is x


def test_inactive_payloads_survive_active_neighbors():
    x = torch.tensor([[0x8000, 0x7FA5], [0x4000, 0xBF80], [0x7FC1, 0]], dtype=torch.uint16).view(torch.bfloat16)
    original = x.clone()
    project_subspace_steering(x, torch.tensor([1.0, 0.0]), 1.0, torch.tensor([[-0.0], [0.5], [0.0]]), inplace=True)
    assert torch.equal(x[::2].view(torch.uint16), original[::2].view(torch.uint16))
    assert torch.equal(x[1], torch.tensor([1.0, -1.0], dtype=x.dtype))


@pytest.mark.parametrize("operand", ["basis", "strength", "token_scale", "gain_delta"])
def test_aliased_parameters_fail_before_mutation(operand):
    x = torch.arange(12, dtype=torch.float32).view(3, 4)
    original = x.clone()
    kwargs = dict(basis=torch.ones(4), strength=torch.ones(1), token_scale=torch.ones(3, 1), gain_delta=torch.ones(4))
    kwargs[operand] = x.flatten()[1:1 + kwargs[operand].numel()].view_as(kwargs[operand])
    with pytest.raises(ValueError, match="overlap"):
        project_subspace_steering(x, **kwargs, inplace=True)
    assert torch.equal(x, original)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_pooled_steering_accepts_adjacent_spans(dtype):
    pool = torch.zeros(640, dtype=torch.uint8)
    x = pool[512:576].view(dtype).reshape(2, -1).fill_(2)
    scale = pool[504:512].view(torch.float32).reshape(2, 1)
    scale[:, 0] = torch.tensor([0.5, -0.0])
    basis = pool[576:].view(torch.float32)[:x.shape[1]]
    basis[0] = 1.0
    original = pool.clone()
    expected = project_subspace_steering(x, basis, 1.0, scale)
    assert not steering_output_overlaps(x, x[:, :0])
    assert project_subspace_steering(x, basis, 1.0, scale, inplace=True) is x
    assert torch.equal(x, expected)
    assert torch.equal(pool[:512], original[:512])
    assert torch.equal(pool[576:], original[576:])


@pytest.mark.parametrize("offset", [0, 68])
def test_pooled_steering_rejects_overlap_at_either_end(offset):
    pool = torch.arange(96, dtype=torch.uint8)
    x = pool[16:72].view(torch.bfloat16).view(2, 14)
    scale = pool[offset:].view(torch.float32)[::4][:2, None]
    original = pool.clone()
    with pytest.raises(ValueError, match="overlap"):
        project_subspace_steering(x, torch.ones(14), 1.0, scale, inplace=True)
    assert torch.equal(pool, original)


def test_fake_pool_uses_storage_identity_and_byte_offsets():
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        pool = torch.empty(128, dtype=torch.uint8)
        output = pool[16:80].view(torch.bfloat16).view(2, 16)
        adjacent = pool[80:88].view(torch.float32).view(2, 1)
        overlapping = pool[76:84].view(torch.float32).view(2, 1)
        assert not steering_output_overlaps(output, adjacent)
        assert not steering_output_overlaps(output, torch.empty_like(overlapping))
        assert steering_output_overlaps(output, overlapping)
        with pytest.raises(ValueError, match="overlap"):
            project_subspace_steering(output, torch.ones(16), 1.0, overlapping, inplace=True)


@pytest.mark.parametrize("stride", [(0, 1), (4, 0), (3, 1), (4, 2), (2, 4)])
def test_inplace_rejects_overlapping_cpu_elements_before_writing(stride):
    backing = torch.arange(32, dtype=torch.float32)
    original = backing.clone()
    x = backing.as_strided((3, 4), stride)
    with pytest.raises(ValueError, match="in-place"):
        project_subspace_steering(x, torch.ones(4), 1.0, torch.ones(3, 1), inplace=True)
    assert torch.equal(backing, original)


def test_inplace_accepts_disjoint_interleaved_cpu_elements():
    backing = torch.arange(16, dtype=torch.float32)
    expected = backing.clone()
    x = backing.as_strided((3, 4), (2, 3))
    expected.as_strided(x.shape, x.stride())[:, 0].mul_(0.5)
    basis = torch.tensor([1.0, 0.0, 0.0, 0.0])
    assert project_subspace_steering(x, basis, 0.5, torch.ones(3, 1), inplace=True) is x
    assert torch.equal(backing, expected)


def test_cuda_row_layout_validation_without_device_execution():
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        basis = torch.empty(16, device="cuda")
        scale = torch.empty(3, 1, device="cuda")
        for stride in ((24, 1), (15, 1), (32, 2), (16, 0), (0, 1)):
            x = torch.empty_strided((3, 16), stride, device="cuda", dtype=torch.bfloat16)
            if stride == (24, 1):
                assert project_subspace_steering(x, basis, 1.0, scale, inplace=True) is x
            else:
                # Scalar zero strength with no gain/addend preserves identity even on stepped views.
                assert project_subspace_steering(x, basis, 0.0, scale, inplace=True) is x
                with pytest.raises(ValueError, match="in-place"):
                    project_subspace_steering(x, basis, 1.0, scale, inplace=True)
                with pytest.raises(ValueError, match="in-place"):
                    project_subspace_steering(x, basis, 0.0, scale, addend=torch.empty_like(x), inplace=True)


@pytest.mark.parametrize("bf16_projection", [False, True])
@pytest.mark.parametrize("owner", ["functional", "scratch", "persistent", "external", "alias", "unknown"])
def test_shard_attention_only_mutates_exclusive_outputs(bf16_projection, owner):
    from hyperflare_recipes.recipes.deepseek41 import decoder

    attention = decoder.PreparedAttention.__new__(decoder.PreparedAttention)
    attention.release_examples()
    x, layer = _inputs(4, 16)
    pool = torch.zeros(8, 24, dtype=x.dtype)
    att = pool[:4, :16].copy_(x)
    residual = pool[3:7] if owner == "alias" else pool[4:]
    if bf16_projection:
        cls = decoder.PreparedBF16GroupedOutputProjection
        attention.output_projection = cls.__new__(cls)
        projection = decoder.UnquantizedProjection.__new__(decoder.UnquantizedProjection)
        attention.output_projection.wo_b = projection
    else:
        cls = decoder.PreparedGroupedOutputProjection
        projection = attention.output_projection = cls.__new__(cls)
    projection.output = att if owner == "persistent" else None
    attention.external_tail = owner == "external"
    if owner == "scratch":
        attention.scratch = att
    if owner == "unknown":
        attention = object()
    scale = torch.tensor([[0.25], [0.0], [1.0], [-0.0]])
    original = pool.clone()
    expected = steer_attention(att, layer, scale)
    result = decoder._steer_shard_attention(attention, att, residual, layer, scale)
    assert torch.equal(result.view(torch.uint16), expected.view(torch.uint16))
    assert (result is att) == (owner == "functional")
    if owner == "functional":
        original[:4, :16].copy_(expected)
    assert torch.equal(pool.view(torch.uint16), original.view(torch.uint16))


def test_rejects_overlapping_rows_and_broadcast_scales():
    x, layer = _inputs(3, 16)
    original = x.clone()
    with pytest.raises(ValueError, match="in-place"):
        steer_attention(x[:1].expand_as(x), layer, torch.ones(3, 1), inplace=True)
    with pytest.raises(ValueError, match="FP32 scale"):
        steer_shared_expert(x, layer, torch.ones(1, 1), inplace=True)
    assert torch.equal(x, original)


def test_compiled_projection_uses_live_scales():
    x, layer = _inputs(4, 32)

    @torch.compile(backend="eager", fullgraph=True)
    def run(source, scale):
        return steer_attention(source.clone(), layer, scale, inplace=True)

    for scale in (torch.zeros(4, 1), torch.tensor([[0.25], [-0.0], [1.0], [0.5]]), torch.ones(4, 1)):
        assert torch.equal(run(x, scale).view(torch.int16), steer_attention(x, layer, scale).view(torch.int16))


@pytest.mark.parametrize("steer", [steer_attention, steer_shared_expert])
@pytest.mark.parametrize("active", [0, 128, 256])
@pytest.mark.parametrize("hidden", [4096, 5120])
def test_cpu_projection_cost(steer, active, hidden):
    x, layer = _inputs(256, hidden)
    scale = torch.zeros(256, 1)
    scale[:active] = 0.75

    def measure(inplace):
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as profile:
            result = steer(x, layer, scale, inplace=inplace)
        ops = [event for event in profile.events() if event.name.startswith("aten::")]
        # Count positive self allocations once, not again on each parent event.
        allocated = sum(max(event.self_cpu_memory_usage, 0) for event in ops)
        return result, len(ops), sum(event.self_cpu_memory_usage > 0 for event in ops), allocated

    expected, before, alloc_before, bytes_before = measure(False)
    actual, after, alloc_after, bytes_after = measure(True)
    print(
        f"{steer.__name__} hidden={hidden} active={active}: aten={before}->{after}, "
        f"allocating_events={alloc_before}->{alloc_after}, bytes={bytes_before}->{bytes_after}"
    )
    assert torch.equal(expected.view(torch.int16), actual.view(torch.int16))
    assert bytes_after < bytes_before
    if not active:
        assert after < before
        assert bytes_after < x.nbytes
