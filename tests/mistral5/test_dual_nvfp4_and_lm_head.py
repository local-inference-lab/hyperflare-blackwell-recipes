"""CPU unit tests for Mistral 5 --dual-nvfp4-decode and MXFP8/NVFP4 --lm-head-quantization."""
from __future__ import annotations

import pytest
import torch

from hyperflare_recipes.recipes.mistral5.bootstrap import (
    PreparationConfig,
    _preparation_identities,
)
from hyperflare_recipes.recipes.mistral5.decoder import _is_mxfp8_weight
from hyperflare_recipes.recipes.mistral5.recipe import (
    LMHeadQuantizationParameters,
    Mistral5Parameters,
)


def test_lm_head_quantization_accepts_bf12_mxfp8_nvfp4() -> None:
    for fmt in (None, "bf12", "mxfp8", "nvfp4"):
        params = Mistral5Parameters(
            lm_head_quantization=LMHeadQuantizationParameters(lm_head_quantization=fmt)
        )
        cfg = PreparationConfig(parameters=params)
        assert cfg.lm_head_quantization == fmt

    with pytest.raises(ValueError, match="lm_head_quantization"):
        PreparationConfig(
            parameters=Mistral5Parameters(
                lm_head_quantization=LMHeadQuantizationParameters(lm_head_quantization="int4")
            )
        )


def test_dual_nvfp4_decode_default_and_identity_separation() -> None:
    base_cfg = PreparationConfig(parameters=Mistral5Parameters())
    assert base_cfg.dual_nvfp4_decode is False

    dual_cfg = PreparationConfig(parameters=Mistral5Parameters(dual_nvfp4_decode=True))
    assert dual_cfg.dual_nvfp4_decode is True

    mxfp8_cfg = PreparationConfig(
        parameters=Mistral5Parameters(
            dual_nvfp4_decode=True,
            lm_head_quantization=LMHeadQuantizationParameters(lm_head_quantization="mxfp8"),
        )
    )

    t0, ns0, i0 = _preparation_identities({"dim": 3072}, ["h0"], base_cfg, 2)
    t1, ns1, i1 = _preparation_identities({"dim": 3072}, ["h0"], dual_cfg, 2)
    t2, ns2, i2 = _preparation_identities({"dim": 3072}, ["h0"], mxfp8_cfg, 2)

    assert ns0 == {}
    assert ns1 == {"dual_nvfp4_decode": True}
    assert ns2 == {"dual_nvfp4_decode": True, "lm_head_quantization": "mxfp8"}
    assert len({t0, t1, t2}) == 3
    assert len({i0, i1, i2}) == 3


def test_is_mxfp8_weight_rejects_non_mxfp8_objects() -> None:
    assert _is_mxfp8_weight(torch.zeros(4, 4)) is False
    assert _is_mxfp8_weight(object()) is False
