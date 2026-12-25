# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU backend-selection checks for SM103 expanded BF16 projections and edge-case dense paths."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from b12x.preparation.tuning import BackendConfig

from hyperflare_recipes.components import sm103_projection as projection


def test_dense_backends_preserve_fp32_and_unaligned_paths():
    fp32_query = projection.DenseProjectionQuery(
        rows=16,
        in_features=128,
        out_features=4096,
        out_dtype="float32",
    )
    assert projection._dense_backends(fp32_query) == ("cublaslt", "cutlass", "cudnn")

    unaligned_bf16_out = projection.DenseProjectionQuery(
        rows=16,
        in_features=128,
        out_features=4,
        out_dtype="bfloat16",
    )
    assert projection._dense_backends(unaligned_bf16_out) == ("cublaslt",)

    unaligned_bf16_in = projection.DenseProjectionQuery(
        rows=16,
        in_features=12,
        out_features=16,
        out_dtype="bfloat16",
    )
    assert projection._dense_backends(unaligned_bf16_in) == ("cublaslt",)

    unaligned_fp32_out = projection.DenseProjectionQuery(
        rows=16,
        in_features=128,
        out_features=2,
        out_dtype="float32",
    )
    assert projection._dense_backends(unaligned_fp32_out) == ("cublaslt",)


@pytest.mark.parametrize("rows", [1, 32])
def test_expanded_backends_admit_cute_dsl_for_low_m_k128(rows):
    query = projection.PackedProjectionQuery(
        recipe="mxfp8",
        rows=rows,
        in_features=128,
        padded_in_features=128,
        out_features=64,
        global_scale_kind="none",
        workspace_form="provided",
    )
    assert query.mode == "expanded"
    assert projection.TUNING.candidate_contract_version == 3
    assert projection._backends(query) == ("cute-dsl", "tinygemm", "cutlass")
    assert projection.TUNING.default_config(query, None) == BackendConfig(backend="cute-dsl")
    projection.TUNING.validate_config(query, BackendConfig(backend="cute-dsl"), None)


@pytest.mark.parametrize("rows", [33, 64])
def test_expanded_backends_exclude_cute_dsl_above_32_rows(rows):
    query = projection.PackedProjectionQuery(
        recipe="mxfp8",
        rows=rows,
        in_features=128,
        padded_in_features=128,
        out_features=64,
        global_scale_kind="none",
        workspace_form="provided",
    )
    assert query.mode == "expanded"
    assert projection._backends(query) == ("tinygemm", "cutlass")
    assert projection.TUNING.default_config(query, None) == BackendConfig(backend="tinygemm")
    projection.TUNING.validate_config(query, BackendConfig(backend="tinygemm"), None)
    projection.TUNING.validate_config(query, BackendConfig(backend="cutlass"), None)
    with pytest.raises(ValueError, match="unsupported"):
        projection.TUNING.validate_config(query, BackendConfig(backend="cute-dsl"), None)


def test_expanded_backends_exclude_cute_dsl_when_k_not_multiple_of_128():
    query = projection.PackedProjectionQuery(
        recipe="nvfp4",
        rows=16,
        in_features=64,
        padded_in_features=128,
        out_features=64,
        global_scale_kind="multiplier",
        workspace_form="provided",
    )
    assert query.mode == "expanded"
    assert projection._backends(query) == ("tinygemm", "cutlass")
    assert projection.TUNING.default_config(query, None) == BackendConfig(backend="tinygemm")
    with pytest.raises(ValueError, match="unsupported"):
        projection.TUNING.validate_config(query, BackendConfig(backend="cute-dsl"), None)


def test_expanded_backends_exclude_tinygemm_when_n_not_multiple_of_16():
    low_m_narrow = projection.PackedProjectionQuery(
        recipe="mxfp8",
        rows=16,
        in_features=128,
        padded_in_features=128,
        out_features=24,
        global_scale_kind="none",
        workspace_form="provided",
    )
    assert projection._backends(low_m_narrow) == ("cute-dsl", "cutlass")
    assert projection.TUNING.default_config(low_m_narrow, None) == BackendConfig(backend="cute-dsl")
    with pytest.raises(ValueError, match="unsupported"):
        projection.TUNING.validate_config(low_m_narrow, BackendConfig(backend="tinygemm"), None)

    high_m_narrow = projection.PackedProjectionQuery(
        recipe="mxfp8",
        rows=33,
        in_features=128,
        padded_in_features=128,
        out_features=24,
        global_scale_kind="none",
        workspace_form="provided",
    )
    assert projection._backends(high_m_narrow) == ("cutlass",)
    assert projection.TUNING.default_config(high_m_narrow, None) == BackendConfig(backend="cutlass")
    for bad in ("cute-dsl", "tinygemm"):
        with pytest.raises(ValueError, match="unsupported"):
            projection.TUNING.validate_config(high_m_narrow, BackendConfig(backend=bad), None)

    unaligned_nvfp4 = projection.PackedProjectionQuery(
        recipe="nvfp4",
        rows=2,
        in_features=8,
        padded_in_features=16,
        out_features=8,
        global_scale_kind="multiplier",
        workspace_form="provided",
    )
    assert projection._backends(unaligned_nvfp4) == ("cutlass",)
    assert projection.TUNING.default_config(unaligned_nvfp4, None) == BackendConfig(
        backend="cutlass"
    )


def test_fp4_mode_backends_unchanged():
    query = projection.PackedProjectionQuery(
        recipe="nvfp4",
        rows=64,
        in_features=128,
        padded_in_features=128,
        out_features=128,
        global_scale_kind="multiplier",
        workspace_form="provided",
    )
    assert query.mode == "fp4"
    assert projection._backends(query) == ("cute-dsl",)
    assert projection.TUNING.default_config(query, None) == BackendConfig(backend="cute-dsl")


def test_backends_rejects_unexpected_mode():
    with pytest.raises(ValueError, match="unsupported .* mode"):
        projection._backends(SimpleNamespace(mode="unknown"))
