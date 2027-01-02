# SPDX-FileCopyrightText: Copyright (c) 2026 TechnoSmack
# SPDX-License-Identifier: Apache-2.0

"""Layer-1 CPU unit, contract, and picklability tests for the Nemotron-3.5 retrieval recipe."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import pytest
from google.protobuf import json_format

from ignition.preparation import execution, runtime_core_pb2 as pb
from ignition.preparation.encode import encode_server_config
from hyperflare_recipes.recipes import resolve
from hyperflare_recipes.recipes.nemotron_retrieval import bootstrap, config as nr_config, contract, frontend
from hyperflare_recipes.recipes.nemotron_retrieval.recipe import (
    EMBED_1B_RECIPE,
    EMBED_8B_RECIPE,
    RERANK_1B_RECIPE,
    RERANK_8B_RECIPE,
)


class _DummyVisionEncoder:
    def __init__(self, capacity: int) -> None:
        self.capacity = capacity

    def forward(self) -> None:
        return None


class _DummyTextEncoder:
    def forward_bucket(self, token_cap: int, batch_cap: int, seq_cap: int) -> None:
        del token_cap, batch_cap, seq_cap


def _sample_cfg(mode: str = "embed", *, max_image_size: int = 1120) -> nr_config.NemotronRetrievalConfig:
    return nr_config.NemotronRetrievalConfig(
        mode=mode,
        weight_prefix="model." if mode == "rerank" else "",
        hidden_size=1536,
        intermediate_size=4096,
        num_hidden_layers=26,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=96,
        vocab_size=131072,
        rms_norm_eps=1e-5,
        max_seq_len=nr_config.MAX_SEQ_LEN,
        rope_theta=1_000_000.0,
        rope_type="yarn",
        rope_factor=16.0,
        rope_beta_fast=32.0,
        rope_beta_slow=1.0,
        rope_original_max_pos=16384,
        rope_apply_yarn_scaling=False,
        llama_4_scaling_beta=0.1,
        image_token_id=10,
        pad_token_id=11,
        vision=nr_config.NemotronVisionConfig(max_image_size=max_image_size),
        served_model_name=f"nvidia/Nemotron-3.5-{'Rerank' if mode == 'rerank' else 'Embed'}-1B-NVFP4",
    )


def test_forward_wrappers_are_picklable():
    v_fwd = bootstrap.PreparedVisionForward(_DummyVisionEncoder(1024))
    e_fwd = bootstrap.PreparedEncodeBucketForward(_DummyTextEncoder(), 512, 8, 512)

    v_rt = pickle.loads(pickle.dumps(v_fwd))
    e_rt = pickle.loads(pickle.dumps(e_fwd))

    assert v_rt.encoder.capacity == 1024
    assert (e_rt.token_cap, e_rt.batch_cap, e_rt.seq_cap) == (512, 8, 512)
    v_rt()
    e_rt()


@pytest.mark.parametrize("mode,out_kind", [("embed", pb.EMBEDDING_F32), ("rerank", pb.SCORE_F32)])
def test_multimodal_encode_contract_round_trips_and_binds_vision_feature_slots(mode, out_kind):
    cfg = _sample_cfg(mode, max_image_size=896)
    vision_caps = (64, 256, 1024)
    sigs = {
        f"vision_p{cap}": execution.GraphSignature(
            kind="vision",
            batch_capacity=1,
            token_capacity=cap,
            inputs=(
                "vision_pixel_values",
                "vision_position_ids",
                "vision_cu_seqlens",
                "vision_num_patches",
                "vision_slot",
                "vision_generation",
                "vision_feature_offset",
                "vision_feature_slot",
            ),
            output_bindings=(),
        )
        for cap in vision_caps
    }
    sigs["encode_p512_b8_t512"] = execution.GraphSignature(
        kind="encode",
        batch_capacity=8,
        token_capacity=512,
        packed_token_capacity=512,
        inputs=(
            "live_rows",
            "row_generations",
            "query_lengths",
            "token_ids",
            "prompt_positions",
            "vision_feature_slots",
        ),
        output_bindings=(execution.OutputReadback("out_b8", rank_zero_only=True),),
    )

    mc = contract.prepare(sigs, cfg, feature_slots=8, vision_caps=vision_caps)
    assert mc["vision"]["patch_capacities"] == list(vision_caps)
    assert mc["vision"]["feature_slots"] == 8
    assert mc["vision"]["patch_features"] == cfg.vision.patch_features
    assert mc["frontend"]["image_tokens"]["span"]["max_tokens"] == cfg.vision.max_image_span_tokens
    assert frontend.image_settings(cfg)["max_image_size"] == 896

    # Protobuf round-trip and encode_server_config validation
    msg = json_format.ParseDict(mc, pb.ModelContract())
    decoded = pb.ModelContract()
    decoded.ParseFromString(msg.SerializeToString())
    enc_graphs = [g for g in decoded.graphs if g.kind == pb.ENCODE]
    vis_graphs = [g for g in decoded.graphs if g.kind == pb.VISION]
    assert len(enc_graphs) == 1
    assert len(vis_graphs) == len(vision_caps)
    assert enc_graphs[0].outputs[0].kind == out_kind
    assert any(
        b.source == pb.IMAGE_FEATURE_SLOT and b.indexing == pb.SUBMISSION_ROW and b.padding == -1
        for b in enc_graphs[0].inputs
    )
    assert all(len(g.outputs) == 0 and g.state_rows_per_request == 0 for g in vis_graphs)

    server_cfg = encode_server_config(
        model_id=cfg.served_model_name,
        identity="a" * 64,
        model_contract=mc,
        max_sequence_tokens=cfg.max_seq_len,
        frontend={"tokenizer": {}, "eos_token_ids": [], "prompt_encoder": pb.PROMPT_RAW_TEXT},
        assets={"tokenizer": {"path": "/tmp/tokenizer.json", "sha256": "0" * 64}},
        max_active=8,
    )
    assert server_cfg["max_sequence_tokens"] == nr_config.MAX_SEQ_LEN == 16384
    assert server_cfg["model_contract"]["vision"]["patch_capacities"] == list(vision_caps)


def test_catalog_resolution_and_config_matching(tmp_path: Path):
    for recipe in (EMBED_1B_RECIPE, RERANK_1B_RECIPE, EMBED_8B_RECIPE, RERANK_8B_RECIPE):
        cp = recipe.checkpoints[0]
        resolved = resolve(cp.alias)
        assert resolved.recipe.name == recipe.name
        assert len(cp.revision) == 40
        assert cp.device_bytes <= cp.stored_bytes
        assert recipe.context == nr_config.MAX_SEQ_LEN == 16384
        assert recipe.page_tokens == 0

    cfg_json = {
        "model_type": "mistral3",
        "architectures": ["Mistral3Model"],
        "text_config": {"model_type": "ministral3", "hidden_size": 1536},
        "vision_config": {"model_type": "pixtral"},
    }
    assert nr_config.matches_nemotron_retrieval_config(cfg_json)
    if hasattr(EMBED_1B_RECIPE, "matches_config"):
        assert EMBED_1B_RECIPE.matches_config(cfg_json)
        assert not EMBED_8B_RECIPE.matches_config(cfg_json)
        assert not RERANK_1B_RECIPE.matches_config(cfg_json)

    # _snapshot_identity changes when safetensors header changes
    (tmp_path / "config.json").write_text(json.dumps(cfg_json), encoding="utf-8")
    shard = tmp_path / "model.safetensors"
    header1 = b'{"a":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}'
    shard.write_bytes(len(header1).to_bytes(8, "little") + header1 + b"\x00\x00")
    id1 = bootstrap._snapshot_identity(tmp_path)
    header2 = b'{"a":{"dtype":"F16","shape":[1],"data_offsets":[0,2]}}'
    shard.write_bytes(len(header2).to_bytes(8, "little") + header2 + b"\x00\x00")
    id2 = bootstrap._snapshot_identity(tmp_path)
    assert id1 != id2


def test_declare_weights_and_load_linear_scale_validation():
    import torch
    from ignition.preparation.rebuild_manifest import declare_weights, declared_views
    from hyperflare_recipes.recipes.nemotron_retrieval import weights as nr_weights

    # 1. Verify declare_weights + declared_views traverse vision/text layers for embed (score=None) and rerank.
    dummy_t = torch.zeros((2, 2), dtype=torch.bfloat16)
    v_layer = nr_weights.VisionLayerWeights(
        attention_norm=dummy_t,
        q_proj=dummy_t,
        k_proj=dummy_t,
        v_proj=dummy_t,
        o_proj=dummy_t,
        ffn_norm=dummy_t,
        gate_proj=dummy_t,
        up_proj=dummy_t,
        down_proj=dummy_t,
    )
    t_layer = nr_weights.TextLayerWeights(
        input_layernorm=dummy_t,
        q_proj=dummy_t,
        k_proj=dummy_t,
        v_proj=dummy_t,
        o_proj=dummy_t,
        post_attention_layernorm=dummy_t,
        gate_proj=dummy_t,
        up_proj=dummy_t,
        down_proj=dummy_t,
    )
    v_weights = nr_weights.VisionWeights(
        patch_conv=dummy_t,
        ln_pre=dummy_t,
        layers=(v_layer,),
        projector_norm=dummy_t,
        patch_merger=dummy_t,
        linear_1=dummy_t,
        linear_2=dummy_t,
    )
    embed_w = nr_weights.NemotronRetrievalWeights(
        vision=v_weights, embed_tokens=dummy_t, layers=(t_layer,), norm=dummy_t, score=None
    )
    rerank_w = nr_weights.NemotronRetrievalWeights(
        vision=v_weights, embed_tokens=dummy_t, layers=(t_layer,), norm=dummy_t, score=dummy_t
    )
    embed_decl = declare_weights(embed_w, components=("vision", "embed_tokens", "norm", "score"))
    rerank_decl = declare_weights(rerank_w, components=("vision", "embed_tokens", "norm", "score"))
    embed_views = list(declared_views(embed_decl))
    rerank_views = list(declared_views(rerank_decl))
    # 6 vision non-layer + 9 vision layer + 1 embed_tokens + 9 text layer + 1 norm = 26 (rerank +1 score = 27)
    assert len(embed_views) == 26
    assert len(rerank_views) == 27

    # 2. Verify _load_linear rejects invalid NVFP4 / MXFP8 scale dtypes, shapes, and non-finite values.
    class _FakeReader:
        def __init__(self, tensors: dict[str, torch.Tensor]) -> None:
            self._t = tensors

        def has(self, name: str) -> bool:
            return name in self._t

        def get(self, name: str) -> torch.Tensor:
            return self._t[name]

    cpu = torch.device("cpu")
    # Wrong NVFP4 scale dtype
    with pytest.raises(ValueError, match="float8_e4m3fn"):
        nr_weights._load_linear(
            _FakeReader({
                "p.weight_packed": torch.zeros((4, 8), dtype=torch.uint8),
                "p.weight_scale": torch.ones((4, 1), dtype=torch.bfloat16),
                "p.weight_global_scale": torch.tensor(1.0),
                "p.input_global_scale": torch.tensor(1.0),
            }),
            "p",
            cpu,
        )
    # Zero NVFP4 global scale
    with pytest.raises(ValueError, match="weight_global_scale"):
        nr_weights._load_linear(
            _FakeReader({
                "p.weight_packed": torch.zeros((4, 8), dtype=torch.uint8),
                "p.weight_scale": torch.ones((4, 1), dtype=torch.float8_e4m3fn),
                "p.weight_global_scale": torch.tensor(0.0),
                "p.input_global_scale": torch.tensor(1.0),
            }),
            "p",
            cpu,
        )
    # Wrong MXFP8 scale dtype
    with pytest.raises(ValueError, match="uint8 or float8_e8m0fnu"):
        nr_weights._load_linear(
            _FakeReader({
                "p.weight": torch.zeros((4, 32), dtype=torch.float8_e4m3fn),
                "p.weight_scale": torch.ones((4, 1), dtype=torch.float8_e4m3fn),
            }),
            "p",
            cpu,
        )
    # Non-finite MXFP8 E8M0 (0xFF) scale
    with pytest.raises(ValueError, match="0xFF"):
        nr_weights._load_linear(
            _FakeReader({
                "p.weight": torch.zeros((4, 32), dtype=torch.float8_e4m3fn),
                "p.weight_scale": torch.full((4, 1), 0xFF, dtype=torch.uint8),
            }),
            "p",
            cpu,
        )
