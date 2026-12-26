# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Small's preparation identity and strict checkpoint validation."""

import hashlib
import json
from pathlib import Path

import pytest

from hyperflare_recipes.recipes.inkling2.bootstrap import (
    preparation_identity,
    preparation_identity_payload,
)
from hyperflare_recipes.recipes.inkling2.config import ModelConfig, TextConfig


@pytest.fixture
def small():
    return json.loads((Path(__file__).parent / "fixtures/inkling2_small_nvfp4_config.json").read_text())


def test_small_preparation_identity(small):
    model = ModelConfig.from_dict(small)
    assert type(model.text) is TextConfig
    assert model.text.cache_config is model.text
    headers = ["00" * 32]
    payload = preparation_identity_payload(model, headers, world_size=4, decoder_layers=48)
    assert payload["contract"] == "inkling2.paged-text.v2"
    base_digest = preparation_identity(model, headers, world_size=4, decoder_layers=48)
    assert base_digest == hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode()
    ).hexdigest()

    # Every preparation option that changes weights or execution graphs must mutate the identity.
    variants = (
        dict(draft_head_quantization="nvfp4"),
        dict(draft_body_quantization="mxfp8"),
        dict(markov_head_quantization="fp8"),
        dict(online_mxfp8=True, online_mxfp8_scope="all"),
        dict(online_mxfp8=True, online_mxfp8_scope="with-vocabulary-head"),
        dict(expert_scale_compression="csf"),
        dict(row_shard_prefill=True),
        dict(prefill_a16_max_tokens=2048),
    )
    digests = {base_digest}
    for kwargs in variants:
        digest = preparation_identity(model, headers, world_size=4, decoder_layers=48, **kwargs)
        assert digest not in digests, f"identity collision for {kwargs}"
        digests.add(digest)


@pytest.mark.parametrize("flag", ["pre_norm_pre_affine", "final_norm_pre_affine"])
def test_small_requires_explicit_affine_flags(small, flag):
    del small["text_config"][flag]
    with pytest.raises(ValueError, match=flag):
        ModelConfig.from_dict(small)


def test_small_rejects_parameter_groups_without_nvfp4(small):
    small["quantization_config"] = {"model": {"parameter_groups": [{"tensors": ["weight"]}]}}
    with pytest.raises(ValueError, match="NVFP4"):
        ModelConfig.from_dict(small)


def test_small_does_not_load_mini_precision_sidecar(small, tmp_path):
    del small["quantization_config"]
    (tmp_path / "config.json").write_text(json.dumps(small))
    (tmp_path / "hf_quant_config.json").write_text('{"quant_algo": "NVFP4"}')
    with pytest.raises(ValueError, match="NVFP4"):
        ModelConfig.load(tmp_path)


def test_small_rejects_loop_geometry(small):
    small["text_config"]["loop_config"] = dict(core_start=6, core_end=18, num_passes=3, gate_rank=64)
    with pytest.raises(ValueError, match="unsupported fields: loop_config"):
        ModelConfig.from_dict(small)


def test_small_rejects_mini_expert_geometry(small):
    small["text_config"].update(hidden_size=2304, intermediate_size=1152, n_routed_experts=128)
    with pytest.raises(ValueError, match="geometry"):
        ModelConfig.from_dict(small)
