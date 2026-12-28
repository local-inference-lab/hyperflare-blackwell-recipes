# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit and serving-contract tests for XLM-RoBERTa-Large ENCODE recipes (bge-m3, bge-reranker-v2-m3)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ignition.errors import UsageError
from ignition.parameters import ParameterContext, SpeculationParameters
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.execution import GraphSignature, OutputReadback

from hyperflare_recipes.parameters import OnlineMXFP8Parameters
from hyperflare_recipes.recipes import resolve
from hyperflare_recipes.recipes.xlm_roberta_encoder.bootstrap import resolve_precision
from hyperflare_recipes.recipes.xlm_roberta_encoder.config import (
    ENCODE_BUCKETS_512,
    XlmrEncoderConfig,
    default_buckets_for,
    matches_xlmr_encoder_config,
)
from hyperflare_recipes.recipes.xlm_roberta_encoder.contract import prepare as prepare_contract
from hyperflare_recipes.recipes.xlm_roberta_encoder.frontend import frontend_contract
from hyperflare_recipes.recipes.xlm_roberta_encoder.recipe import (
    EMBED_RECIPE,
    RERANK_RECIPE,
    XlmrEncoderParameters,
    _match_embed,
    _match_rerank,
)


def _sample_config(*, rerank: bool = False, max_pos: int = 8194) -> dict:
    return {
        "model_type": "xlm-roberta",
        "architectures": ["XLMRobertaForSequenceClassification" if rerank else "XLMRobertaModel"],
        "hidden_size": 1024,
        "num_hidden_layers": 24,
        "num_attention_heads": 16,
        "intermediate_size": 4096,
        "vocab_size": 250002,
        "max_position_embeddings": max_pos,
        "pad_token_id": 1,
        "bos_token_id": 0,
        "eos_token_id": 2,
        "layer_norm_eps": 1e-5,
        "num_labels": 1,
    }


def test_recipe_aliases_and_config_matching():
    assert resolve("bge-m3").recipe is EMBED_RECIPE
    assert resolve("bge-reranker-v2-m3").recipe is RERANK_RECIPE
    assert EMBED_RECIPE.page_tokens == 0
    assert RERANK_RECIPE.page_tokens == 0
    assert EMBED_RECIPE.context == 8192
    assert RERANK_RECIPE.context == 8192

    emb_cfg = _sample_config(rerank=False)
    rr_cfg = _sample_config(rerank=True)
    assert matches_xlmr_encoder_config(emb_cfg)
    assert matches_xlmr_encoder_config(rr_cfg)
    assert _match_embed(emb_cfg)
    assert not _match_embed(rr_cfg)
    assert _match_rerank(rr_cfg)
    assert not _match_rerank(emb_cfg)
    assert not matches_xlmr_encoder_config({**emb_cfg, "hidden_size": 768})
    assert not matches_xlmr_encoder_config({**emb_cfg, "model_type": "bert"})


def test_parameters_default_lossless_bf16_and_online_mxfp8_scopes():
    defaults = EMBED_RECIPE.parameters
    assert isinstance(defaults, XlmrEncoderParameters)
    assert defaults.online_mxfp8.enabled is False
    assert resolve_precision(defaults) == (False, False, "bf16")

    mxfp8_fp8 = XlmrEncoderParameters(
        online_mxfp8=OnlineMXFP8Parameters(
            enabled=True,
            supported_scopes=("mxfp8-fp8attn", "mxfp8"),
            default_scope="mxfp8-fp8attn",
        )
    )
    assert resolve_precision(mxfp8_fp8) == (True, True, "mxfp8-fp8fmha")

    mxfp8_bf16 = XlmrEncoderParameters(
        online_mxfp8=OnlineMXFP8Parameters(
            enabled=True,
            scope="mxfp8",
            supported_scopes=("mxfp8-fp8attn", "mxfp8"),
            default_scope="mxfp8-fp8attn",
        )
    )
    assert resolve_precision(mxfp8_bf16) == (True, False, "mxfp8-bf16attn")

    ctx = ParameterContext(recipe=EMBED_RECIPE, checkpoint=EMBED_RECIPE.checkpoints[0], world_size=1)
    bad_scope = XlmrEncoderParameters(
        online_mxfp8=OnlineMXFP8Parameters(
            enabled=False,
            scope="mxfp8",
            supported_scopes=("mxfp8-fp8attn", "mxfp8"),
            default_scope="mxfp8-fp8attn",
        )
    )
    with pytest.raises(UsageError):
        bad_scope.validate(ctx)

    with_spec = XlmrEncoderParameters(speculation=SpeculationParameters(draft_tokens=1))
    with pytest.raises(UsageError):
        with_spec.validate(ctx)


def test_bucket_tiers_respect_helios_encode_geometry():
    assert default_buckets_for(512) == ENCODE_BUCKETS_512
    buckets_8k = default_buckets_for(8192)
    assert len(buckets_8k) == 21
    for packed, batch, seq_cap in buckets_8k:
        assert 1 <= batch <= 64
        assert 1 <= seq_cap <= packed
        assert packed <= 16384


def test_config_load_and_optional_fp8_scales(tmp_path: Path):
    (tmp_path / "config.json").write_text(json.dumps(_sample_config(rerank=False)), encoding="utf-8")
    cfg = XlmrEncoderConfig.load(tmp_path)
    assert cfg.mode == "embed"
    assert cfg.max_seq_len == 8192
    assert cfg.qkv_scales is None

    scales = [[0.03, 0.04, 0.02] for _ in range(24)]
    (tmp_path / "fp8_attn_scales.json").write_text(json.dumps({"qkv_scales": scales}), encoding="utf-8")
    cfg2 = XlmrEncoderConfig.load(tmp_path)
    assert cfg2.qkv_scales is not None and len(cfg2.qkv_scales) == 24

    (tmp_path / "config.json").write_text(json.dumps(_sample_config(rerank=True, max_pos=514)), encoding="utf-8")
    cfg_rr = XlmrEncoderConfig.load(tmp_path)
    assert cfg_rr.mode == "rerank"
    assert cfg_rr.max_seq_len == 512


@pytest.mark.parametrize("rerank", [False, True])
def test_encode_contract_and_frontend_framing(tmp_path: Path, rerank: bool):
    (tmp_path / "config.json").write_text(json.dumps(_sample_config(rerank=rerank)), encoding="utf-8")
    cfg = XlmrEncoderConfig.load(tmp_path)
    out_buf = "scores_b2" if rerank else "embeddings_b2"
    sigs = {
        "encode_p64_b2_t64": GraphSignature(
            kind="encode",
            batch_capacity=2,
            token_capacity=64,
            packed_token_capacity=64,
            inputs=("live_rows", "row_generations", "query_lengths", "token_ids", "prompt_positions"),
            output_bindings=(OutputReadback(out_buf, rank_zero_only=True),),
        )
    }
    mc = prepare_contract(sigs, cfg)
    assert mc["vocabulary"] == 0
    assert mc["input_vocabulary"] == 250002
    assert mc["cache"]["page_tokens"] == 0
    assert mc["cache"]["page_tables"] == []
    assert mc["cache"]["regions"] == []
    assert len(mc["graphs"]) == 1
    g = mc["graphs"][0]
    assert g["kind"] == p.ENCODE
    by_buf = {inp["buffer"]: inp for inp in g["inputs"]}
    assert by_buf["token_ids"]["padding"] == 1
    assert by_buf["prompt_positions"]["value_offset"] == 2
    assert by_buf["row_generations"]["source"] == p.REQUEST_GENERATION
    expected_out_kind = p.SCORE_F32 if rerank else p.EMBEDDING_F32
    assert g["outputs"][0]["kind"] == expected_out_kind

    fe = frontend_contract(cfg)["encode"]
    if rerank:
        assert fe["pair_prefix_tokens"] == [0]
        assert fe["pair_doc_prefix_tokens"] == [2, 2]
        assert fe["pair_suffix_tokens"] == [2]
        assert fe["allow_pretokenized"] is False
    else:
        assert fe["single_prefix_tokens"] == [0]
        assert fe["single_suffix_tokens"] == [2]
        assert fe["allow_pretokenized"] is True
