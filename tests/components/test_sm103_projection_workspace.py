"""Expanded projection matrices and GEMM workspaces occupy separate byte ranges."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from b12x.gemm.blockscaled import _a16
from b12x.preparation.tuning import BackendConfig
from flashinfer import gemm
from flashinfer.gemm import gemm_base
from hyperflare_recipes.components import sm103_projection as projection


@pytest.mark.parametrize("rows", [1, 8, 9])
def test_low_latency_candidate_respects_row_capacity(rows):
    query = projection.PackedProjectionQuery(recipe="mxfp8", rows=rows, in_features=128,
        padded_in_features=128, out_features=128, global_scale_kind="none", workspace_form="provided")
    config = BackendConfig(backend="cutedsl_low_latency:-1")
    candidates = projection.TUNING.parameters(query, None)["backend"]
    if rows <= 8:
        assert config.backend in candidates
        projection.TUNING.validate_config(query, config, None)
    else:
        assert config.backend not in candidates
        with pytest.raises(ValueError, match="unsupported"):
            projection.TUNING.validate_config(query, config, None)


def test_expanded_nvfp4_separates_matrix_and_aligned_gemm_workspace(monkeypatch):
    query = projection.PackedProjectionQuery(recipe="nvfp4", rows=2, in_features=8,
        padded_in_features=16, out_features=8, global_scale_kind="multiplier",
        workspace_form="provided")
    monkeypatch.setattr(gemm_base, "DEFAULT_WORKSPACE_SIZE", 512)
    monkeypatch.setattr(torch.cuda, "device", lambda *args: nullcontext())
    monkeypatch.setattr(_a16, "_stream_context", lambda *args: nullcontext())
    expanded_shapes, calls = [], []
    class Expansion:
        def __getitem__(self, grid):
            return lambda values, scales, gain, output, *args: expanded_shapes.append(output.shape)
    monkeypatch.setattr(gemm, "mm_bf16", lambda source, weight, **kwargs: calls.append((weight, kwargs)))
    size = projection.workspace_bytes(query)
    state = projection.PreparedPackedProjection(query, "cublaslt", torch.device("cpu"),
        {"expand": Expansion()}, size, None)
    source = torch.empty((2, 8), dtype=torch.bfloat16)
    weight = torch.empty((8, 8), dtype=torch.uint8)
    scales = torch.empty(512, dtype=torch.uint8)
    gain = torch.ones(1)
    output = torch.empty_like(source)
    workspace = torch.empty(size, dtype=torch.uint8)
    assert state.run(source, weight, scales, gain, out=output, workspace=workspace) is output
    assert expanded_shapes == [torch.Size((8, 8))]
    matrix, options = calls[0]
    assert matrix.shape == (8, 8) and matrix.data_ptr() == workspace.data_ptr()
    offset = options["workspace_buffer"].data_ptr() - workspace.data_ptr()
    assert offset >= matrix.nbytes and offset % 256 == 0
    assert options["workspace_buffer"].nbytes == 512


def test_explicit_a16_mxfp8_query_selects_expanded_bf16_plan(monkeypatch):
    from b12x.gemm import blockscaled

    values = torch.empty((256, 128), dtype=torch.float8_e4m3fn)
    monkeypatch.setattr(blockscaled, "weight_parts", lambda _: (values, None, None, False))
    weight = SimpleNamespace(padded_in_features=128)
    source = torch.empty((8, 128), dtype=torch.bfloat16)
    output = torch.empty((8, 256), dtype=torch.bfloat16)
    queries = {
        mode: projection.query_for(
            source, weight, output, workspace_form="provided", activation_mode=mode
        )
        for mode in ("auto", "a16", "quantized")
    }
    assert queries["auto"].mode == "quantized"
    assert queries["quantized"].mode == "quantized"
    a16 = queries["a16"]
    assert a16.mode == "expanded" and a16.expanded and a16.resident
    projection.TUNING.validate_query(a16, None)
    assert projection.TUNING.parameters(a16, None)["backend"] == projection._BF16_BACKENDS
    assert projection.TUNING.encode_query(a16) != projection.TUNING.encode_query(queries["auto"])
    restored = projection.PackedProjectionQuery(**dict(projection.TUNING.encode_query(a16)))
    assert restored == a16
    plan = projection.plan(a16, weight=(values, torch.empty(1, dtype=torch.uint8)))
    assert plan.query == a16
