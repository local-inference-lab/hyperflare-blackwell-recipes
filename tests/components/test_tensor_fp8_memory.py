# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tensor-FP8 activation lifetimes during graph declaration and binding."""

import threading

import pytest
import torch
from b12x.gemm import blockscaled
from ignition.preparation.tuning import RecordedPreparationSession
from torch.multiprocessing.reductions import StorageWeakRef

from hyperflare_recipes.components.linear import prepare_projection
from hyperflare_recipes.components.tensor_fp8 import TensorFP8Projection, TensorFP8Weight


@pytest.fixture
def session():
    # Exercise the declaration queue without initializing the CUDA compiler or device.
    session = RecordedPreparationSession.__new__(RecordedPreparationSession)
    session._thread = threading.get_ident()
    session.state = "OPEN"
    session._tune_status = "collecting"
    session._recorded_requests = {}
    session._finalizers = []
    return session


@pytest.fixture
def weight():
    packed = blockscaled.TensorFP8LinearWeight(
        values=torch.zeros((128, 128), dtype=torch.float8_e4m3fn),
        scale_mma=torch.full((32, 4, 1, 4, 1, 1), 127, dtype=torch.uint8),
        block_scale=torch.ones(1, 1), output_scale=torch.ones(1),
        in_features=128, padded_in_features=128, out_features=128,
    )
    return TensorFP8Weight(packed, torch.ones(()))


@pytest.mark.parametrize("rows", [7, 4096])
def test_recording_a_decoder_does_not_allocate_private_fp8_activations(session, weight, rows):
    source = torch.empty((rows, 128), dtype=torch.bfloat16)
    output = torch.empty_like(source)
    layers = [prepare_projection(source, weight, output, session=session, name=f"layer{i}", workspace=None)
              for i in range(4)]
    # All layers coexist before the decoder can switch to invocation-local outputs.
    live_bytes = sum(op.quantized.nbytes for op in layers if op.quantized is not None and not op.quantized.is_meta)
    assert live_bytes == 0
    if rows == 7:
        expected = blockscaled.query_from_call(torch.empty_like(source, dtype=torch.float8_e4m3fn), weight.packed)
        assert all(op.plan.query == expected for op in layers)


def test_recorded_requests_release_functional_projection_examples(session, weight):
    source = torch.empty((8, 128), dtype=torch.bfloat16)
    output = torch.empty((8, 256), dtype=torch.bfloat16)[:, :128]
    staging = torch.empty(4096, dtype=torch.uint8)
    refs = [StorageWeakRef(t.untyped_storage()) for t in (source, output, staging)]
    op = TensorFP8Projection(source, weight, output, session=session, name="verify", staging=staging)
    op.functional(session=session)
    del source, output, staging
    assert "verify" in session._recorded_requests
    assert [ref.expired() for ref in refs] == [True, True, True]
    assert op.output_layout == ((8, 128), (256, 1), torch.bfloat16)


@pytest.mark.parametrize("rows", [7, 128])
def test_finalization_binds_only_the_nonfunctional_outputs(session, weight, rows):
    source = torch.empty((rows, 128), dtype=torch.bfloat16)
    staging = torch.full((source.numel() + 16,), 17, dtype=torch.uint8)
    private, supplied, local = [
        TensorFP8Projection(source, weight, torch.empty_like(source), session=session, name=str(i), staging=buffer)
        for i, buffer in enumerate((None, staging, None))
    ]
    local.functional(session=session)
    for finalize in session._finalizers:
        finalize()
    assert local.quantized is None
    assert private.quantized.shape == source.shape and private.quantized.dtype == torch.float8_e4m3fn
    assert private.quantized.device == source.device and private.quantized.is_contiguous()
    private.quantized.zero_()
    assert (staging == 17).all()
    supplied.quantized.zero_()
    assert not staging[:source.numel()].any() and (staging[source.numel():] == 17).all()
