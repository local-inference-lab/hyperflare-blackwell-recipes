# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU regression tests for FunctionalTensor / FakeTensor unwrapping across tracing guards."""

from __future__ import annotations

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch._subclasses.functional_tensor import FunctionalTensor, FunctionalTensorMode

from hyperflare_recipes.components import (
    _cuda_device,
    hyperconnection_combine,
    hyperconnection_decode_pdl,
    ordered_row_topk,
    owner_topk,
    row_ownership,
    side_streams,
)


def _wrap_functional(tensor: torch.Tensor) -> torch.Tensor:
    with FunctionalTensorMode():
        return FunctionalTensor.to_functional(tensor)


def test_shared_unwrap_and_concreteness_helpers():
    real = torch.zeros((4, 8), dtype=torch.bfloat16)
    meta = torch.empty((4, 8), dtype=torch.bfloat16, device="meta")
    wrapped_real = _wrap_functional(real)
    wrapped_meta = _wrap_functional(meta)

    assert _cuda_device.unwrap_functional_tensor(real) is real
    assert _cuda_device.unwrap_functional_tensor(wrapped_real) is real
    assert _cuda_device.is_fake_or_meta_tensor(real) is False
    assert _cuda_device.is_fake_or_meta_tensor(wrapped_real) is False
    assert _cuda_device.is_fake_or_meta_tensor(meta) is True
    assert _cuda_device.is_fake_or_meta_tensor(wrapped_meta) is True

    assert _cuda_device.is_concrete_tensor(real) is True
    assert _cuda_device.is_concrete_tensor(wrapped_real) is True
    assert _cuda_device.concrete_data_ptr(real) == real.data_ptr()
    assert _cuda_device.concrete_data_ptr(wrapped_real) == real.data_ptr()
    assert _cuda_device.is_concrete_tensor(meta) is False
    assert _cuda_device.is_concrete_tensor(wrapped_meta) is False
    assert _cuda_device.concrete_data_ptr(meta) is None
    assert _cuda_device.concrete_data_ptr(wrapped_meta) is None

    with FakeTensorMode():
        fake = torch.empty((4, 8), dtype=torch.bfloat16)
        wrapped_fake = _wrap_functional(fake)
        assert _cuda_device.unwrap_functional_tensor(wrapped_fake) is fake
        assert _cuda_device.is_fake_or_meta_tensor(fake) is True
        assert _cuda_device.is_fake_or_meta_tensor(wrapped_fake) is True
        assert _cuda_device.is_concrete_tensor(fake) is False
        assert _cuda_device.is_concrete_tensor(wrapped_fake) is False
        assert _cuda_device.concrete_data_ptr(fake) is None
        assert _cuda_device.concrete_data_ptr(wrapped_fake) is None


def test_side_streams_tensor_byte_span_handles_functional_fake_and_real_aliases():
    real = torch.zeros((4, 8), dtype=torch.bfloat16)
    wrapped_real = _wrap_functional(real)
    span_real = side_streams._tensor_byte_span(real)
    span_wrapped_real = side_streams._tensor_byte_span(wrapped_real)
    assert span_real == span_wrapped_real

    with FakeTensorMode():
        base = torch.empty((8, 8), dtype=torch.bfloat16)
        alias_view = base[:4]
        disjoint_view = base[4:]
        w_base = _wrap_functional(base)
        w_alias = _wrap_functional(alias_view)
        w_disjoint = _wrap_functional(disjoint_view)

        span_base = side_streams._tensor_byte_span(w_base)
        span_alias = side_streams._tensor_byte_span(w_alias)
        span_disjoint = side_streams._tensor_byte_span(w_disjoint)
        assert span_base is not None and span_alias is not None and span_disjoint is not None
        assert span_base[0] == span_alias[0] == span_disjoint[0]
        assert side_streams._spans_may_overlap(span_base[1], span_base[2], span_alias[1], span_alias[2])
        assert not side_streams._spans_may_overlap(span_alias[1], span_alias[2], span_disjoint[1], span_disjoint[2])

        # _check_disjoint must succeed on disjoint FunctionalTensor(FakeTensor) views and reject overlapping ones
        anchor = _wrap_functional(torch.empty((1,), dtype=torch.bfloat16))
        side_streams._check_disjoint(anchor, (w_alias,), (w_disjoint,))
        with pytest.raises(ValueError, match="alias"):
            side_streams._check_disjoint(anchor, (w_base,), (w_alias,))


def test_ordered_row_topk_disjoint_and_fake_mode_checks_unwrap_functional_tensors():
    real = torch.zeros((4, 8), dtype=torch.float32)
    with FakeTensorMode():
        scores = torch.empty((4, 8), dtype=torch.float32)
        lengths = torch.empty((4,), dtype=torch.int32)
        indices = torch.empty((4, 8), dtype=torch.int32)
        out_scores = torch.empty((4, 4), dtype=torch.float32)
        alias_out = scores[:, :4]

        w_scores = _wrap_functional(scores)
        w_lengths = _wrap_functional(lengths)
        w_indices = _wrap_functional(indices)
        w_out = _wrap_functional(out_scores)
        w_alias = _wrap_functional(alias_out)

        # Disjoint FunctionalTensor(FakeTensor) operands succeed without calling data_ptr()
        ordered_row_topk._check_disjoint(w_scores, w_lengths, w_indices, w_out)
        # Overlapping view of the same underlying FakeTensor storage is still caught
        with pytest.raises(ValueError, match="disjoint"):
            ordered_row_topk._check_disjoint(w_scores, w_lengths, w_indices, w_alias)

        # FakeTensor and FunctionalTensor(FakeTensor) in the same FakeTensorMode agree
        ordered_row_topk._check_fake_modes(scores, w_scores, w_out)
        # Mixing a concrete tensor with FunctionalTensor(FakeTensor) still fails closed
        with pytest.raises(ValueError, match="mix real and FakeTensor"):
            ordered_row_topk._check_fake_modes(real, w_scores)


def test_owner_topk_fused_skips_cpu_execution_on_functional_fake_tensors():
    with FakeTensorMode():
        indices = torch.empty((4, 8), dtype=torch.int32)
        scores = torch.empty((4, 8), dtype=torch.float32)
        active = torch.empty((4,), dtype=torch.bool)
        rank = torch.empty((1,), dtype=torch.int64)
        out = torch.empty((4, 4), dtype=torch.int32)
        with FunctionalTensorMode():
            owner_topk.owner_topk_fused(
                FunctionalTensor.to_functional(indices),
                FunctionalTensor.to_functional(scores),
                None,
                FunctionalTensor.to_functional(active),
                FunctionalTensor.to_functional(rank),
                FunctionalTensor.to_functional(out),
                rows=4,
                owner_rows=4,
                world=1,
                local_topk=8,
                topk=4,
                encode_bf16=False,
            )


def test_row_ownership_and_hyperconnection_guards_handle_functional_fake_tensors():
    # FunctionalTensor wrapping a misaligned real tensor must still fail alignment guards
    buf = torch.zeros((32,), dtype=torch.bfloat16)
    misaligned = buf[1:17].view(2, 8)
    assert misaligned.data_ptr() % 16 != 0
    w_misaligned = _wrap_functional(misaligned)
    with pytest.raises(ValueError, match="16-byte aligned"):
        hyperconnection_combine._check_shared_projected_alignment(w_misaligned)

    # FunctionalTensor wrapping a real aligned tensor passes alignment guards
    aligned = buf[:16].view(2, 8)
    assert aligned.data_ptr() % 16 == 0
    hyperconnection_combine._check_shared_projected_alignment(_wrap_functional(aligned))

    with FakeTensorMode():
        ft = torch.empty((4, 16), dtype=torch.bfloat16)
        w_ft = _wrap_functional(ft)
        ft_cuda = torch.empty((4, 16), dtype=torch.bfloat16, device="cuda:0")
        w_ft_cuda = _wrap_functional(ft_cuda)

        assert row_ownership._is_concrete_tensor(w_ft) is False
        # Must return cleanly without attempting data_ptr() on FunctionalTensor(FakeTensor) (CPU or CUDA)
        hyperconnection_combine._check_shared_projected_alignment(w_ft)
        hyperconnection_decode_pdl._check_cuda_operands_aligned((w_ft, w_ft_cuda))
