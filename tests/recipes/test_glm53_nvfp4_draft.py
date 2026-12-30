# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for GLM-5.3 opt-in NVFP4 MTP draft quantization."""

import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.block_fp8 import BlockFP8Weight
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.vocabulary import nvfp4_draft_head, nvfp4_draft_projection
from hyperflare_recipes.recipes.glm53 import weights as glm_weights
from hyperflare_recipes.recipes.glm53.recipe import RECIPE as GLM53_RECIPE
from hyperflare_recipes.recipes.glm53.recipe import _nvfp4_draft_head_bytes
from hyperflare_recipes.recipes.glm53.weights import MTPWeights

cuda = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires CUDA and FLARE_RUN_CUDA_TESTS=1",
)


def _make_mxfp8_weight(rows: int, cols: int, device, seed: int):
    from b12x.gemm.blockscaled import pack_mxfp8_linear_weight
    from b12x.quantization.mxfp8 import quantize_mxfp8_rows_torch

    gen = torch.Generator(device=device).manual_seed(seed)
    bf16 = torch.randn((rows, cols), generator=gen, device=device, dtype=torch.bfloat16) * 0.25
    encoded = quantize_mxfp8_rows_torch(bf16)
    scales = encoded.scale_rows.view(torch.uint8).reshape(rows, cols // 32)
    return bf16, pack_mxfp8_linear_weight(encoded.values, scales)


def _make_block_fp8_weight(rows: int, cols: int, device, seed: int):
    gen = torch.Generator(device=device).manual_seed(seed)
    bf16 = torch.randn((rows, cols), generator=gen, device=device, dtype=torch.bfloat16) * 0.25
    blocks = bf16.float().view(rows // 128, 128, cols // 128, 128)
    scales = (blocks.abs().amax(dim=(1, 3)) / 448.0).clamp_min(1e-8).contiguous()
    quant = (blocks / scales[:, None, :, None]).to(torch.float8_e4m3fn).reshape(rows, cols).contiguous()
    return bf16, BlockFP8Weight(quant, scales)


def test_glm53_parameters_draft_quantization_defaults_and_validation():
    params = GLM53_RECIPE.parameters
    assert params.draft_quantization.draft_head_quantization is None
    assert params.draft_quantization.draft_head_choices == ("nvfp4", "mxfp8")
    assert params.draft_projection_quantization is None

    enabled = replace(
        params,
        draft_quantization=replace(params.draft_quantization, draft_head_quantization="nvfp4"),
        draft_projection_quantization="nvfp4",
    )
    assert enabled.draft_quantization.draft_head_quantization == "nvfp4"
    assert enabled.draft_projection_quantization == "nvfp4"

    with pytest.raises(ValueError, match="draft_projection_quantization"):
        replace(params, draft_projection_quantization="mxfp8")


def test_nvfp4_draft_projection_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="positive chunk size"):
        nvfp4_draft_projection(torch.zeros((64, 128), dtype=torch.bfloat16), rows_per_chunk=0)
    with pytest.raises(ValueError, match="BF16, MXFP8LinearWeight, BlockFP8Weight, or TensorFP8Weight"):
        nvfp4_draft_projection(SimpleNamespace(out_features=128, in_features=128))
    with pytest.raises(ValueError, match="contiguous BF16"):
        nvfp4_draft_projection(torch.zeros((64, 128), dtype=torch.float32))


@cuda
@torch.no_grad()
def test_nvfp4_draft_projection_rejects_mxfp8_without_scale_rows():
    from b12x.gemm.blockscaled import MXFP8LinearWeight

    device = torch.device("cuda", 0)
    _, mxfp8_weight = _make_mxfp8_weight(128, 256, device, seed=7)
    stripped_inner = replace(mxfp8_weight.weight, scale_rows=None)
    stripped = MXFP8LinearWeight(
        weight=stripped_inner,
        in_features=mxfp8_weight.in_features,
        padded_in_features=mxfp8_weight.padded_in_features,
        out_features=mxfp8_weight.out_features,
    )
    with pytest.raises(ValueError, match="scale_rows"):
        nvfp4_draft_projection(stripped)


@cuda
@torch.no_grad()
def test_nvfp4_draft_projection_bf16_matches_nvfp4_draft_head_bit_for_bit():
    device = torch.device("cuda", 0)
    gen = torch.Generator(device=device).manual_seed(11)
    bf16 = torch.randn((256, 512), generator=gen, device=device, dtype=torch.bfloat16) * 0.25

    via_head = nvfp4_draft_head(bf16, rows_per_chunk=96)
    via_proj = nvfp4_draft_projection(bf16, rows_per_chunk=96)
    assert torch.equal(via_head.values, via_proj.values)
    assert torch.equal(via_head.scale_mma.view(torch.uint8), via_proj.scale_mma.view(torch.uint8))
    assert torch.equal(via_head.global_scale, via_proj.global_scale)


@cuda
@torch.no_grad()
@pytest.mark.parametrize("fmt", ["mxfp8", "block_fp8"])
def test_nvfp4_draft_projection_chunking_and_matmul_fidelity(fmt):
    from b12x.gemm.blockscaled import NVFP4LinearWeight
    from hyperflare_recipes.components.linear import prepare_projection
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda", 0)
    rows, cols = 256, 512
    if fmt == "mxfp8":
        orig_bf16, source_weight = _make_mxfp8_weight(rows, cols, device, seed=42)
    else:
        orig_bf16, source_weight = _make_block_fp8_weight(rows, cols, device, seed=43)

    # Chunk size 96 crosses both 64-row and 128-row scale block boundaries and must match single-chunk conversion.
    nvfp4_chunked = nvfp4_draft_projection(source_weight, rows_per_chunk=96)
    nvfp4_full = nvfp4_draft_projection(source_weight, rows_per_chunk=rows)
    assert isinstance(nvfp4_chunked, NVFP4LinearWeight)
    assert nvfp4_chunked.out_features == rows
    assert nvfp4_chunked.in_features == cols
    assert nvfp4_chunked.activation_global_scale is None
    assert torch.equal(nvfp4_chunked.values, nvfp4_full.values)
    assert torch.equal(nvfp4_chunked.scale_mma.view(torch.uint8), nvfp4_full.scale_mma.view(torch.uint8))
    assert torch.equal(nvfp4_chunked.global_scale, nvfp4_full.global_scale)

    # Compare NVFP4 matmul against both the original BF16 matrix and BF16-quantized NVFP4 reference.
    gen = torch.Generator(device=device).manual_seed(99)
    x = torch.randn((4, cols), generator=gen, device=device, dtype=torch.bfloat16)
    ref_bf16_out = (x.float() @ orig_bf16.float().T).to(torch.bfloat16)
    ref_nvfp4_weight = nvfp4_draft_head(orig_bf16, rows_per_chunk=rows)

    out_nvfp4 = torch.empty((4, rows), device=device, dtype=torch.bfloat16)
    out_ref_nvfp4 = torch.empty((4, rows), device=device, dtype=torch.bfloat16)
    arena = ScratchArena(device, overlap=False)
    with RecordedPreparationSession(
        device=device, checkpoint=f"test-{fmt}", workload_schema="glm-nvfp4-draft", numerical_policy="default"
    ) as session:
        session.register_scratch(arena)
        proj = prepare_projection(
            x, nvfp4_chunked, out_nvfp4, session=session, name="draft.proj", activation_mode="a16", workspace=arena
        )
        ref_proj = prepare_projection(
            x, ref_nvfp4_weight, out_ref_nvfp4, session=session, name="draft.ref", activation_mode="a16", workspace=arena
        )
        proj.functional(session=session)
        ref_proj.functional(session=session)
        session.tune()
        arena.release_preparation()
        actual = proj(x)
        expected_nvfp4 = ref_proj(x)

    cos_vs_bf16 = torch.nn.functional.cosine_similarity(
        actual.float().flatten(), ref_bf16_out.float().flatten(), dim=0
    )
    cos_vs_nvfp4 = torch.nn.functional.cosine_similarity(
        actual.float().flatten(), expected_nvfp4.float().flatten(), dim=0
    )
    assert cos_vs_bf16.item() > 0.99
    assert cos_vs_nvfp4.item() > 0.99


@cuda
@torch.no_grad()
@pytest.mark.parametrize("rows", [1, 128])
def test_uncalibrated_nvfp4_draft_projections_prepare_with_native_dense_activations(rows):
    """Uncalibrated NVFP4 draft projections (eh_proj, o_proj) must not crash when --native-dense-activations is set."""
    from hyperflare_recipes.components.linear import prepare_projection
    from hyperflare_recipes.recipes.glm53.mla import PreparedGlmMLA
    from hyperflare_recipes.recipes.glm53.mtp import PreparedMTP
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda", 0)
    orig_bf16, mxfp8_w = _make_mxfp8_weight(256, 512, device, seed=77)
    nvfp4_w = nvfp4_draft_projection(mxfp8_w)
    assert nvfp4_w.activation_global_scale is None

    x = torch.randn((rows, 512), device=device, dtype=torch.bfloat16)
    out = torch.empty((rows, 256), device=device, dtype=torch.bfloat16)
    arena = ScratchArena(device, overlap=False)
    with RecordedPreparationSession(
        device=device,
        checkpoint="test-native-dense-act",
        workload_schema="glm-nvfp4-draft",
        numerical_policy="default",
        native_dense_activations=True,
    ) as session:
        session.register_scratch(arena)
        # Confirm that activation_mode="auto" fails under native_dense_activations for uncalibrated NVFP4.
        with pytest.raises(ValueError, match="activation global scale"):
            prepare_projection(
                x, nvfp4_w, out, session=session, name="draft.auto_fails", activation_mode="auto", workspace=arena
            )
        # Using activation_mode="a16" (as PreparedMTP and PreparedGlmMLA select for uncalibrated NVFP4) succeeds.
        proj = prepare_projection(
            x, nvfp4_w, out, session=session, name="draft.a16_ok", activation_mode="a16", workspace=arena
        )
        proj.functional(session=session)
        session.tune()
        arena.release_preparation()
        actual = proj(x)

    ref = (x.float() @ orig_bf16.float().T).to(torch.bfloat16)
    cos = torch.nn.functional.cosine_similarity(actual.float().flatten(), ref.float().flatten(), dim=0)
    assert cos.item() > 0.99

    # Exercise the actual PreparedMTP and PreparedGlmMLA projection preparation call sites with native_dense_activations=True.
    captured_modes = {}

    def spy_prepare_projection(source, weight, output, **kwargs):
        captured_modes[kwargs["name"]] = kwargs.get("activation_mode", "auto")
        return SimpleNamespace(functional=lambda **kw: None)

    eh_nvfp4 = nvfp4_draft_projection(torch.randn((4096, 8192), device=device, dtype=torch.bfloat16) * 0.02)
    o_nvfp4 = nvfp4_draft_projection(
        _make_mxfp8_weight(4096, 8192, device, seed=88)[1]
    )
    assert eh_nvfp4.activation_global_scale is None
    assert o_nvfp4.activation_global_scale is None

    # Verify PreparedMTP selects activation_mode="a16" for uncalibrated NVFP4 eh_proj.
    import hyperflare_recipes.recipes.glm53.mtp as glm_mtp
    from transformers.models.glm5_next.configuration_glm5_next import Glm5NextTextConfig

    orig_mtp_prep = glm_mtp.prepare_projection
    orig_mtp_embed = glm_mtp.PreparedEmbedding
    orig_mtp_mla = glm_mtp.PreparedGlmMLA
    try:
        glm_mtp.prepare_projection = spy_prepare_projection
        glm_mtp.PreparedEmbedding = lambda *a, **kw: SimpleNamespace()
        glm_mtp.PreparedGlmMLA = lambda *a, **kw: SimpleNamespace()
        text_cfg = Glm5NextTextConfig(
            vocab_size=154880,
            hidden_size=4096,
            intermediate_size=12288,
            moe_intermediate_size=2048,
            num_hidden_layers=45,
            num_attention_heads=64,
            n_routed_experts=288,
            n_shared_experts=1,
            first_k_dense_replace=3,
            q_lora_rank=1536,
            kv_lora_rank=512,
            qk_nope_head_dim=256,
            qk_rope_head_dim=0,
            v_head_dim=256,
            linear_num_heads=64,
            linear_head_dim=128,
            linear_conv_kernel_dim=4,
            index_n_heads=32,
            index_head_dim=128,
        )
        fake_scratch = SimpleNamespace(
            embedded=torch.empty((rows, 4096), device=device, dtype=torch.bfloat16),
            joined=torch.empty((rows, 8192), device=device, dtype=torch.bfloat16),
            residual=torch.empty((rows, 4096), device=device, dtype=torch.bfloat16),
            normalized=torch.empty((rows, 4096), device=device, dtype=torch.bfloat16),
            attention_output=torch.empty((rows, 4096), device=device, dtype=torch.bfloat16),
            mlp_output=torch.empty((rows, 4096), device=device, dtype=torch.bfloat16),
            hidden=torch.empty((rows, 4096), device=device, dtype=torch.bfloat16),
            attention=SimpleNamespace(),
            moe=SimpleNamespace(),
        )
        fake_weights = SimpleNamespace(
            shard=TensorParallelShard(0, 2),
            tree=SimpleNamespace(
                config=SimpleNamespace(text_config=text_cfg),
                model=SimpleNamespace(language_model=SimpleNamespace(embed_tokens=SimpleNamespace(weight=None))),
            ),
            mtp=SimpleNamespace(
                tensors={
                    "enorm": None,
                    "hnorm": None,
                    "eh_proj": eh_nvfp4,
                    "input_layernorm": None,
                    "post_attention_layernorm": None,
                    "shared_head.norm": None,
                },
                attention={"o_proj": o_nvfp4},
                mlp=None,
                draft_head=None,
            ),
        )
        fake_meta = SimpleNamespace(
            token_ids=torch.zeros((rows,), device=device, dtype=torch.int64),
            hidden=torch.empty((rows, 4096), device=device, dtype=torch.bfloat16),
            num_tokens=None,
            indexed=SimpleNamespace(block_table=torch.zeros((rows, 1), device=device, dtype=torch.int32)),
        )
        PreparedMTP(
            fake_weights,
            None,
            fake_meta,
            mode="decode",
            session=SimpleNamespace(native_dense_activations=True),
            name="mtp",
            workspace=None,
            runtime=None,
            vocabulary_runtime=None,
            coordinator=None,
            scratch=fake_scratch,
            cache_only=True,
        )
        assert captured_modes["mtp.eh_proj"] == "a16"
    finally:
        glm_mtp.prepare_projection = orig_mtp_prep
        glm_mtp.PreparedEmbedding = orig_mtp_embed
        glm_mtp.PreparedGlmMLA = orig_mtp_mla

    # Verify PreparedGlmMLA selects activation_mode="a16" for uncalibrated NVFP4 o_proj while keeping "auto" elsewhere.
    import hyperflare_recipes.recipes.glm53.mla as glm_mla
    from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextAttention

    captured_modes.clear()
    orig_mla_prep = glm_mla.prepare_projection
    orig_mla_batched_unq = glm_mla.BatchedUnquantizedProjection
    orig_mla_indexer = glm_mla.PreparedGlmIndexer
    orig_mla_writer = glm_mla.PreparedLatentCacheWriter
    orig_mla_sparse = glm_mla.PreparedSparseMLA
    try:
        glm_mla.prepare_projection = spy_prepare_projection
        glm_mla.BatchedUnquantizedProjection = lambda *a, **kw: SimpleNamespace()
        glm_mla.PreparedGlmIndexer = lambda *a, **kw: SimpleNamespace()
        glm_mla.PreparedLatentCacheWriter = lambda *a, **kw: SimpleNamespace()
        glm_mla.PreparedSparseMLA = lambda *a, **kw: SimpleNamespace()
        heads = 32
        mla_cfg = Glm5NextTextConfig(
            vocab_size=154880,
            hidden_size=4096,
            intermediate_size=12288,
            moe_intermediate_size=2048,
            num_hidden_layers=45,
            num_attention_heads=64,
            n_routed_experts=288,
            n_shared_experts=1,
            first_k_dense_replace=3,
            q_lora_rank=1536,
            kv_lora_rank=512,
            qk_nope_head_dim=256,
            qk_rope_head_dim=0,
            v_head_dim=256,
            linear_num_heads=64,
            linear_head_dim=128,
            linear_conv_kernel_dim=4,
            index_n_heads=32,
            index_head_dim=128,
        )
        mla_cfg.indexer_types = [*mla_cfg.indexer_types, "full"]
        with torch.device("meta"):
            mla_mod = Glm5NextTextAttention(mla_cfg, 45).eval()
        fake_attn_weights = {
            "qkv_a_proj": torch.empty((2208, 4096), device=device, dtype=torch.bfloat16),
            "q_b_proj": torch.empty((heads * 256, 1536), device=device, dtype=torch.bfloat16),
            "kv_b_proj": torch.empty((heads * 512, 512), device=device, dtype=torch.bfloat16),
            "o_proj": o_nvfp4,
            "q_a_layernorm.weight": torch.ones((1536,), device=device, dtype=torch.bfloat16),
            "kv_a_layernorm.weight": torch.ones((512,), device=device, dtype=torch.bfloat16),
        }
        mla_scratch = glm_mla.MLAScratch.allocate(rows, heads, 1, "decode", device)
        fake_state = SimpleNamespace(
            cache=torch.empty((4, 64, 528), device=device, dtype=torch.uint8),
            index=SimpleNamespace(cache=torch.empty((1, 64, 132), device=device, dtype=torch.uint8)),
        )
        fake_mla_meta = SimpleNamespace(
            block_table=torch.zeros((rows, 1), device=device, dtype=torch.int32),
            token_slots=torch.zeros((rows,), device=device, dtype=torch.int64),
        )
        PreparedGlmMLA(
            mla_mod,
            fake_attn_weights,
            torch.empty((rows, 4096), device=device, dtype=torch.bfloat16),
            mla_scratch,
            fake_state,
            fake_mla_meta,
            mode="decode",
            session=SimpleNamespace(native_dense_activations=True),
            name="mtp.mla",
            workspace=SimpleNamespace(overlap=False),
        )
        assert captured_modes["mtp.mla.qkv_a_proj"] == "auto"
        assert captured_modes["mtp.mla.q_b_proj"] == "auto"
        assert captured_modes["mtp.mla.o_proj"] == "a16"
    finally:
        glm_mla.prepare_projection = orig_mla_prep
        glm_mla.BatchedUnquantizedProjection = orig_mla_batched_unq
        glm_mla.PreparedGlmIndexer = orig_mla_indexer
        glm_mla.PreparedLatentCacheWriter = orig_mla_writer
        glm_mla.PreparedSparseMLA = orig_mla_sparse


@cuda
@torch.no_grad()
@pytest.mark.parametrize("world_size", [2, 4])
def test_nvfp4_draft_head_bytes_match_measured_mxfp8_conversion(world_size):
    from ignition.preparation.persistent import allocated_tensor_bytes

    device = torch.device("cuda", 0)
    rows = 154_880 // world_size
    _, mxfp8_shard = _make_mxfp8_weight(rows, 4096, device, seed=200 + world_size)
    torch.cuda.synchronize(device)
    before = allocated_tensor_bytes(device)
    head = nvfp4_draft_projection(mxfp8_shard)
    torch.cuda.synchronize(device)
    measured = allocated_tensor_bytes(device) - before
    declared = _nvfp4_draft_head_bytes(world_size)
    assert abs(measured - declared) <= 512, (measured, declared, type(head))


@cuda
@torch.no_grad()
@pytest.mark.parametrize("o_proj_fmt", ["mxfp8", "block_fp8"])
def test_model_weights_load_quantizes_only_draft_weights_and_fails_closed(monkeypatch, o_proj_fmt):
    from b12x.gemm.blockscaled import MXFP8LinearWeight, NVFP4LinearWeight
    from hyperflare_recipes.recipes.glm53 import model as glm_model

    device = torch.device("cuda", 0)
    _, mxfp8_head = _make_mxfp8_weight(256, 512, device, seed=101)
    eh_bf16 = torch.randn((256, 512), device=device, dtype=torch.bfloat16) * 0.1
    if o_proj_fmt == "mxfp8":
        _, o_proj = _make_mxfp8_weight(256, 512, device, seed=102)
    else:
        _, o_proj = _make_block_fp8_weight(256, 512, device, seed=103)

    temporary_calls = []

    class FakeLoader:
        quantization = {}

        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def load_tensor(self, name):
            return torch.zeros((4,), dtype=torch.bfloat16, device=device)

        def load_tensors(self, names):
            return tuple(self.load_tensor(name) for name in names)

        def load_linear(self, name, rows=None):
            assert name == "lm_head"
            return current_head

        def needs_expert_scale_scratch(self, num_layers, *, mtp=False):
            return False

        def load_mtp(self, scales, *, temporary_draft_proj=False):
            temporary_calls.append(temporary_draft_proj)
            return MTPWeights(
                tensors={"eh_proj": eh_bf16},
                attention={"o_proj": current_o_proj},
                mlp=None,
                draft_head=None,
            )

    def fake_tree(snapshot):
        lm = SimpleNamespace(
            layers=[],
            embed_tokens=SimpleNamespace(weight=None),
            norm=SimpleNamespace(weight=None),
        )
        tree = SimpleNamespace(
            lm_head=SimpleNamespace(out_features=256, weight=None),
            model=SimpleNamespace(language_model=lm),
        )
        tree.get_submodule = lambda path: lm.embed_tokens if path.endswith("embed_tokens") else lm.norm
        return tree

    monkeypatch.setattr(glm_weights, "GlmWeightLoader", FakeLoader)
    monkeypatch.setattr(glm_weights, "require_draft_experts_supported", lambda *a, **kw: None)
    monkeypatch.setattr(glm_model, "create_model_tree", fake_tree)
    manifest = SimpleNamespace(snapshot=Path("unused"))
    shard = TensorParallelShard(0, 1)

    current_head = mxfp8_head
    current_o_proj = o_proj

    # Default off: target and draft keep checkpoint precision, no temporary draft load.
    off = glm_weights.ModelWeights.load(
        manifest, device, shard=shard, mtp=True, language_model_only=True
    )
    assert off.head is mxfp8_head
    assert off.mtp.draft_head is None
    assert off.mtp.tensors["eh_proj"] is eh_bf16
    assert off.mtp.attention["o_proj"] is o_proj
    assert temporary_calls[-1] is False

    # Opt-in head only: only draft.draft_head converts; target lm_head and draft projections stay untouched.
    head_only = glm_weights.ModelWeights.load(
        manifest,
        device,
        shard=shard,
        mtp=True,
        draft_head_quantization="nvfp4",
        language_model_only=True,
    )
    assert head_only.head is mxfp8_head
    assert isinstance(head_only.head, MXFP8LinearWeight)
    assert isinstance(head_only.mtp.draft_head, NVFP4LinearWeight)
    assert head_only.mtp.tensors["eh_proj"] is eh_bf16
    assert head_only.mtp.attention["o_proj"] is o_proj
    assert temporary_calls[-1] is False

    # Opt-in both: draft head and draft projections convert; replaced projections load temporarily.
    both = glm_weights.ModelWeights.load(
        manifest,
        device,
        shard=shard,
        mtp=True,
        draft_head_quantization="nvfp4",
        draft_projection_quantization="nvfp4",
        language_model_only=True,
    )
    assert both.head is mxfp8_head
    assert isinstance(both.mtp.draft_head, NVFP4LinearWeight)
    assert isinstance(both.mtp.tensors["eh_proj"], NVFP4LinearWeight)
    assert isinstance(both.mtp.attention["o_proj"], NVFP4LinearWeight)
    assert temporary_calls[-1] is True

    # Fail closed on unsupported weight formats rather than silently skipping conversion.
    unsupported = SimpleNamespace(out_features=256, in_features=512)
    current_head = unsupported
    with pytest.raises(ValueError, match="BF16, MXFP8LinearWeight, BlockFP8Weight, or TensorFP8Weight"):
        glm_weights.ModelWeights.load(
            manifest, device, shard=shard, mtp=True, draft_head_quantization="nvfp4", language_model_only=True
        )
    current_head = mxfp8_head
    current_o_proj = unsupported
    with pytest.raises(ValueError, match="BF16, MXFP8LinearWeight, BlockFP8Weight, or TensorFP8Weight"):
        glm_weights.ModelWeights.load(
            manifest, device, shard=shard, mtp=True, draft_projection_quantization="nvfp4", language_model_only=True
        )


def test_recipe_prepare_forwards_draft_quantization_to_preparation_config(monkeypatch, tmp_path):
    from ignition import planning
    from ignition.preparation import rank_group
    from hyperflare_recipes.recipes.glm53 import frontend as glm_frontend
    from hyperflare_recipes.recipes.glm53 import recipe as glm_recipe

    captured = {}
    monkeypatch.setattr(glm_frontend, "chat_template_asset", lambda snapshot, cache_dir=None: None)
    monkeypatch.setattr(
        rank_group,
        "prepare_group",
        lambda snapshot, config, fn, **kw: captured.setdefault("config", config),
    )

    gib = 1 << 30
    gpus_tp2 = tuple(planning.Gpu(i, "NVIDIA GB10", f"GPU-{i}", 121 * gib, 118 * gib, (12, 1)) for i in range(2))
    gpus_tp4 = tuple(planning.Gpu(i, "NVIDIA GB10", f"GPU-{i}", 121 * gib, 118 * gib, (12, 1)) for i in range(4))

    base_params = replace(GLM53_RECIPE.parameters, max_concurrency=4)
    plan_default = planning.plan(
        GLM53_RECIPE, GLM53_RECIPE.checkpoints[0], gpus_tp2, selected=(0, 1), parameters=base_params, reserve_bytes=0
    )
    captured.clear()
    glm_recipe.prepare(tmp_path, plan_default, compile_forwards=False, kernel_cache=None, progress=None)
    assert captured["config"].expand_expert_scales is False
    assert captured["config"].draft_head_quantization is None
    assert captured["config"].draft_projection_quantization is None

    enabled_params = replace(
        base_params,
        draft_quantization=replace(base_params.draft_quantization, draft_head_quantization="nvfp4"),
        draft_projection_quantization="nvfp4",
    )
    plan_enabled = planning.plan(
        GLM53_RECIPE, GLM53_RECIPE.checkpoints[0], gpus_tp2, selected=(0, 1), parameters=enabled_params, reserve_bytes=0
    )
    assert plan_enabled.weights_bytes == plan_default.weights_bytes + _nvfp4_draft_head_bytes(2)
    captured.clear()
    glm_recipe.prepare(tmp_path, plan_enabled, compile_forwards=False, kernel_cache=None, progress=None)
    assert captured["config"].expand_expert_scales is False
    assert captured["config"].draft_head_quantization == "nvfp4"
    assert captured["config"].draft_projection_quantization == "nvfp4"

    # SM121 TP4 keeps inline CSF scales unless shared offload extents are used;
    # SM120 and SM103 TP4 still expand expert scales.
    plan_tp4_sm121 = planning.plan(
        GLM53_RECIPE, GLM53_RECIPE.checkpoints[0], gpus_tp4, selected=(0, 1, 2, 3), parameters=base_params, reserve_bytes=0
    )
    captured.clear()
    glm_recipe.prepare(tmp_path, plan_tp4_sm121, compile_forwards=False, kernel_cache=None, progress=None)
    assert captured["config"].expand_expert_scales is False

    shared_extents_params = replace(
        base_params,
        tiered_moe_offload=replace(base_params.tiered_moe_offload, extents_dir=str(tmp_path / "extents")),
    )
    assert shared_extents_params.tiered_moe_offload.uses_shared_extents is True
    plan_tp4_sm121_shared = planning.plan(
        GLM53_RECIPE,
        GLM53_RECIPE.checkpoints[0],
        gpus_tp4,
        selected=(0, 1, 2, 3),
        parameters=shared_extents_params,
        reserve_bytes=0,
    )
    captured.clear()
    glm_recipe.prepare(tmp_path, plan_tp4_sm121_shared, compile_forwards=False, kernel_cache=None, progress=None)
    assert captured["config"].expand_expert_scales is True

    gpus_tp4_sm120 = tuple(planning.Gpu(i, "RTX PRO 6000", f"GPU-{i}", 96 * gib, 94 * gib, (12, 0)) for i in range(4))
    plan_tp4_sm120 = planning.plan(
        GLM53_RECIPE, GLM53_RECIPE.checkpoints[0], gpus_tp4_sm120, selected=(0, 1, 2, 3), parameters=base_params, reserve_bytes=0
    )
    captured.clear()
    glm_recipe.prepare(tmp_path, plan_tp4_sm120, compile_forwards=False, kernel_cache=None, progress=None)
    assert captured["config"].expand_expert_scales is True

    gpus_tp4_sm103 = tuple(planning.Gpu(i, "B300", f"GPU-{i}", 192 * gib, 188 * gib, (10, 3)) for i in range(4))
    (tmp_path / "config.json").write_text(
        '{"quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION", "quantized_layers": {}}}'
    )
    monkeypatch.setattr(glm_weights, "require_draft_experts_supported", lambda *a, **kw: None)
    plan_tp4_sm103 = planning.plan(
        GLM53_RECIPE,
        GLM53_RECIPE.checkpoints[0],
        gpus_tp4_sm103,
        selected=(0, 1, 2, 3),
        parameters=base_params,
        reserve_bytes=0,
    )
    captured.clear()
    glm_recipe.prepare(tmp_path, plan_tp4_sm103, compile_forwards=False, kernel_cache=None, progress=None)
    assert captured["config"].expand_expert_scales is True
    assert captured["config"].expert_activation == "a4"
