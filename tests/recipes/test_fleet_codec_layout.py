# SPDX-License-Identifier: Apache-2.0

"""Unit tests verifying lossless KV codec_layout declarations across all recipes."""

from types import SimpleNamespace

from google.protobuf.json_format import ParseDict
import pytest
import torch

from ignition.components.state import StateLayout
from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as wire

from hyperflare_recipes.recipes.deepseek4 import contract as deepseek4_contract
from hyperflare_recipes.recipes.deepseek41 import contract as deepseek41_contract
from hyperflare_recipes.recipes.ergo import contract as ergo_contract
from hyperflare_recipes.recipes.gemma4 import contract as gemma4_contract
from hyperflare_recipes.recipes.glm53 import contract as glm53_contract
from hyperflare_recipes.recipes.inkling2 import contract as inkling2_contract
from hyperflare_recipes.recipes.inkling2_parallax import contract as inkling2_parallax_contract
from hyperflare_recipes.recipes.kimi3 import contract as kimi3_contract
from hyperflare_recipes.recipes.mimo_v2 import contract as mimo_v2_contract
from hyperflare_recipes.recipes.minimax_m3 import contract as minimax_m3_contract
from hyperflare_recipes.recipes.muse_glimmer import contract as muse_glimmer_contract
from hyperflare_recipes.recipes.muse_spark import contract as muse_spark_contract
from hyperflare_recipes.recipes.nemotron_h import contract as nemotron_h_contract
from hyperflare_recipes.recipes.qwen38 import contract as qwen38_contract
from hyperflare_recipes.recipes.qwen38_dense import contract as qwen38_dense_contract
from hyperflare_recipes.recipes.step5 import contract as step5_contract


def _assert_selene_plan_invariants(contract_dict, pool, buffers):
    """Verify ModelContract protobuf round-trip and every Selene Plan::new invariant."""
    parsed = ParseDict(contract_dict, wire.ModelContract())
    assert parsed.cache.HasField("codec_layout"), "ModelContract must emit cache.codec_layout"
    layout = parsed.cache.codec_layout
    assert layout.revision == 1
    assert len(layout.fields) > 0

    expected_planes = {
        region.storage.buffer: region.storage.nbytes
        for region in parsed.cache.regions
        if region.kind != wire.CONTINUATION_STATE
    }
    by_buffer = {}
    for field in layout.fields:
        by_buffer.setdefault(field.buffer, []).append(field)

    assert "state_pool" in by_buffer, "codec_layout must cover state_pool"
    for plane_name in expected_planes:
        assert plane_name in by_buffer, f"codec_layout missing paged plane {plane_name}"
    assert set(by_buffer) == {"state_pool", *expected_planes}, (
        f"unexpected codec_layout buffers: {set(by_buffer) ^ {'state_pool', *expected_planes}}"
    )

    for buf_name, fields in by_buffer.items():
        unit_bytes = pool.layout.row_bytes if buf_name == "state_pool" else expected_planes[buf_name]
        prev_end = 0
        for field in fields:
            enc = c.CodecEncoding(field.encoding)
            assert field.length > 0
            assert field.offset >= prev_end, f"overlapping or unsorted fields on {buf_name}"
            assert field.offset + field.length <= unit_bytes, f"field exceeds {buf_name} unit_bytes"
            assert field.length % enc.block_bytes == 0, (
                f"{buf_name}@{field.offset} len={field.length} incompatible with {enc.name}"
            )
            assert field.offset % enc.offset_alignment == 0, (
                f"{buf_name}@{field.offset} misaligned for {enc.name}"
            )
            prev_end = field.offset + field.length
    return parsed


def test_kimi3_and_kimi31_codec_layout_and_negative_matching():
    E = c.CodecEncoding
    enc = kimi3_contract.checkpoint_encoding

    layout = StateLayout.from_specs([
        ("layer0.convolution", (3 * 8 * 128, 10), torch.bfloat16),
        ("layer0.recurrent", (8, 128, 128), torch.float32),
        ("layer3.latent", (128 * 576,), torch.uint8),
        ("layer3.indexer", (128 * 132,), torch.uint8),
        ("draft0.latent", (128 * 576 * 2,), torch.uint8),
        ("draft1.latent", (256, 576), torch.float8_e4m3fn),
        ("draft1.key", (256, 2, 128), torch.bfloat16),
        ("last_hidden", (4096,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
    ])
    pages = {
        "layer3.latent": torch.zeros((2, 128 * 576), dtype=torch.uint8),
        "layer3.indexer": torch.zeros((2, 128 * 132), dtype=torch.uint8),
        "draft0.latent": torch.zeros((2, 128 * 576 * 2), dtype=torch.uint8),
    }
    pool = SimpleNamespace(layout=layout, pages=pages)
    buffers = {}
    parsed = _assert_selene_plan_invariants(
        kimi3_contract.prepare({}, buffers, pool, vocabulary=163840, draft_lag=0, vision=False),
        pool,
        buffers,
    )
    by_key = {(f.buffer, f.offset): f.encoding for f in parsed.cache.codec_layout.fields}
    assert by_key[("state_pool", layout.region("layer0.convolution").offset)] == E.CONVOLUTION_20
    assert by_key[("state_pool", layout.region("layer0.recurrent").offset)] == E.FLOAT32_MATRIX_128
    assert by_key[("state_pool", layout.region("layer3.latent").offset)] == E.LATENT_576
    assert by_key[("state_pool", layout.region("layer3.indexer").offset)] == E.INDEX_132
    assert by_key[("state_pool", layout.region("draft0.latent").offset)] == E.BFLOAT16
    assert by_key[("state_pool", layout.region("draft1.latent").offset)] == E.LATENT_576
    assert by_key[("state_pool", layout.region("draft1.key").offset)] == E.BFLOAT16
    assert by_key[("state_pool", layout.region("last_hidden").offset)] == E.BFLOAT16
    assert by_key[("state_pool", layout.region("consumed_tokens").offset)] == E.BYTES
    assert by_key[("cache.layer3.latent", 0)] == E.LATENT_576
    assert by_key[("cache.layer3.indexer", 0)] == E.INDEX_132
    assert by_key[("cache.draft0.latent", 0)] == E.BFLOAT16

    # Negative matching checks: arbitrary 73,728-byte buffers must stay BYTES.
    assert enc("other.blob", torch.uint8, (128 * 576,)) == E.BYTES
    assert enc("layer3.latent", torch.uint8, (64 * 576,)) == E.BYTES
    assert enc("draft1.latent", torch.float8_e4m3fn, (64, 576)) == E.BYTES
    assert enc("draft1.latent", torch.float8_e4m3fn, (128, 512)) == E.BYTES


def test_deepseek41_and_deepseek4_codec_layouts():
    E = c.CodecEncoding

    # DeepSeek-V4.1: WINDOW_FP4 (45) + LATENT_FP4 (47) + BFLOAT16 (2) + BYTES (0)
    layout41 = StateLayout.from_specs([
        ("layer0.window", (128 * 528,), torch.uint8),
        ("layer2.latent_page", (64 * 288,), torch.uint8),
        ("layer2.index_page", (64 * 68,), torch.uint8),
        ("draft0.window", (128 * 528,), torch.uint8),
        ("last_hidden", (5120,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
    ])
    pages41 = {
        "layer2.latent_page": torch.zeros((2, 64 * 288), dtype=torch.uint8),
        "layer2.index_page": torch.zeros((2, 64 * 68), dtype=torch.uint8),
    }
    pool41 = SimpleNamespace(
        layout=layout41,
        pages=pages41,
        config=SimpleNamespace(text={"compress_ratios": [0, 0, 2]}),
    )
    buffers41 = {}
    parsed41 = _assert_selene_plan_invariants(
        deepseek41_contract.prepare({}, buffers41, pool41, page_tokens=128, draft_lag=0),
        pool41,
        buffers41,
    )
    by_key41 = {(f.buffer, f.offset): f.encoding for f in parsed41.cache.codec_layout.fields}
    assert by_key41[("state_pool", layout41.region("layer0.window").offset)] == E.WINDOW_FP4
    assert by_key41[("state_pool", layout41.region("draft0.window").offset)] == E.WINDOW_FP4
    assert by_key41[("state_pool", layout41.region("layer2.latent_page").offset)] == E.LATENT_FP4
    assert by_key41[("state_pool", layout41.region("layer2.index_page").offset)] == E.BYTES
    assert by_key41[("cache.layer2.latent_page", 0)] == E.LATENT_FP4
    assert by_key41[("cache.layer2.index_page", 0)] == E.BYTES

    # DeepSeek-V4: INDEX_132 (41) on C4 index_page, BYTES on 584B latent_page/window
    layout4 = StateLayout.from_specs([
        ("layer0.window", (((128 * 584 + 575) // 576) * 576,), torch.uint8),
        ("layer0.latent_page", (((64 * 584 + 575) // 576) * 576,), torch.uint8),
        ("layer0.index_page", (64 * 132,), torch.uint8),
        ("last_hidden", (4096,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
    ])
    pages4 = {
        "layer0.latent_page": torch.zeros((2, ((64 * 584 + 575) // 576) * 576), dtype=torch.uint8),
        "layer0.index_page": torch.zeros((2, 64 * 132), dtype=torch.uint8),
    }
    pool4 = SimpleNamespace(
        layout=layout4,
        pages=pages4,
        config=SimpleNamespace(text={"compress_ratios": [4]}),
    )
    buffers4 = {}
    parsed4 = _assert_selene_plan_invariants(
        deepseek4_contract.prepare({}, buffers4, pool4, page_tokens=256, draft_lag=0),
        pool4,
        buffers4,
    )
    by_key4 = {(f.buffer, f.offset): f.encoding for f in parsed4.cache.codec_layout.fields}
    assert by_key4[("cache.layer0.index_page", 0)] == E.INDEX_132
    assert by_key4[("cache.layer0.latent_page", 0)] == E.BYTES


@pytest.mark.parametrize("kv_heads,expected_page_enc", [(2, c.CodecEncoding.FP8_PAGE_512), (1, c.CodecEncoding.BYTES)])
def test_qwen38_tp1_vs_tp2_codec_layout(kv_heads, expected_page_enc):
    E = c.CodecEncoding
    layout = StateLayout.from_specs([
        ("gdn.0.recurrent", (24, 128, 128), torch.float32),
        ("gdn.0.convolution", (5120, 10), torch.bfloat16),
        ("ple_convolution", (10240, 16), torch.bfloat16),
        ("last_hidden", (2560,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
    ])
    pool = SimpleNamespace(layout=layout)
    buffers = {}
    regions = [
        c.history_region(buffers, "cache.3.main_k_cache", torch.zeros((2, 64, kv_heads, 256), dtype=torch.float8_e4m3fn), wire.PAGED_KEY_VALUE),
        c.history_region(buffers, "cache.3.main_v_cache", torch.zeros((2, 64, kv_heads, 256), dtype=torch.float8_e4m3fn), wire.PAGED_KEY_VALUE),
        c.history_region(buffers, "cache.3.compressed_k_cache", torch.zeros((2, 16, 128), dtype=torch.bfloat16), wire.PAGED_KEY_VALUE),
    ]
    parsed = _assert_selene_plan_invariants(
        qwen38_contract.prepare({}, buffers, pool, page_tokens=64, draft_lag=1, regions=regions),
        pool,
        buffers,
    )
    by_key = {(f.buffer, f.offset): f.encoding for f in parsed.cache.codec_layout.fields}
    assert by_key[("state_pool", layout.region("gdn.0.recurrent").offset)] == E.FLOAT32_MATRIX_128
    assert by_key[("state_pool", layout.region("gdn.0.convolution").offset)] == E.CONVOLUTION_20
    assert by_key[("state_pool", layout.region("ple_convolution").offset)] == E.CONVOLUTION_32
    assert by_key[("cache.3.main_k_cache", 0)] == expected_page_enc
    assert by_key[("cache.3.main_v_cache", 0)] == expected_page_enc
    assert by_key[("cache.3.compressed_k_cache", 0)] == E.BFLOAT16


def test_remaining_recipes_emit_valid_codec_layouts():
    E = c.CodecEncoding

    # 1. glm53 (typed CodecEncoding refactor keeps exact wire IDs)
    glm_layout = StateLayout.from_specs([
        ("layer0.recurrent", (8, 128, 128), torch.float32),
        ("layer0.convolution", (2048, 10), torch.bfloat16),
        ("layer3.latent_page", (4, 64, 528), torch.uint8),
        ("layer3.index_page", (64, 132), torch.uint8),
        ("last_hidden", (4096,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
    ])
    glm_buffers = {}
    glm_regions = [
        c.history_region(glm_buffers, "cache.3.latent", torch.zeros((2, 4, 64, 528), dtype=torch.uint8), wire.PAGED_LATENT),
        c.history_region(glm_buffers, "cache.3.index", torch.zeros((2, 64, 132), dtype=torch.uint8), wire.PAGED_LATENT),
    ]
    glm_pool = SimpleNamespace(layout=glm_layout)
    _assert_selene_plan_invariants(
        glm53_contract.prepare({}, glm_buffers, glm_pool, page_tokens=256, draft_lag=1, regions=glm_regions),
        glm_pool,
        glm_buffers,
    )

    # 2. qwen38_dense
    qd_layout = StateLayout.from_specs([
        ("layer0.convolution", (10240, 10), torch.bfloat16),
        ("layer0.recurrent", (48, 128, 128), torch.float32),
        ("layer3.key", (128 * 512,), torch.uint8),
        ("last_hidden", (2560,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
    ])
    qd_pool = SimpleNamespace(layout=qd_layout, pages={"layer3.key": torch.zeros((2, 128 * 512), dtype=torch.uint8)})
    qd_buffers = {}
    qd_parsed = _assert_selene_plan_invariants(
        qwen38_dense_contract.prepare({}, qd_buffers, qd_pool, vocabulary=248320),
        qd_pool,
        qd_buffers,
    )
    qd_key = {(f.buffer, f.offset): f.encoding for f in qd_parsed.cache.codec_layout.fields}
    assert qd_key[("cache.layer3.key", 0)] == E.FP8_PAGE_512

    # 3. ergo
    ergo_layout = StateLayout.from_specs([
        ("layer0.key", (128, 2, 256), torch.float8_e4m3fn),
        ("layer1.key", (128 * 512,), torch.uint8),
        ("draft0.key", (128 * 2 * 128 * 2,), torch.uint8),
        ("last_hidden", (4096,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
    ])
    ergo_pool = SimpleNamespace(
        layout=ergo_layout,
        pages={
            "layer1.key": torch.zeros((2, 128 * 512), dtype=torch.uint8),
            "draft0.key": torch.zeros((2, 128 * 2 * 128 * 2), dtype=torch.uint8),
        },
    )
    ergo_buffers = {}
    ergo_parsed = _assert_selene_plan_invariants(
        ergo_contract.prepare({}, ergo_buffers, ergo_pool, vocabulary=131072, drafting=True),
        ergo_pool,
        ergo_buffers,
    )
    ergo_key = {(f.buffer, f.offset): f.encoding for f in ergo_parsed.cache.codec_layout.fields}
    assert ergo_key[("state_pool", ergo_layout.region("layer0.key").offset)] == E.FP8_PAGE_512
    assert ergo_key[("cache.layer1.key", 0)] == E.FP8_PAGE_512
    assert ergo_key[("cache.draft0.key", 0)] == E.BFLOAT16

    # 4. gemma4
    g4_layout = StateLayout.from_specs([
        ("layer0.key", (128 * 512,), torch.uint8),
        ("layer0.value_lo", (128 * 256,), torch.uint8),
        ("last_hidden", (3840,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
    ])
    g4_pool = SimpleNamespace(
        layout=g4_layout,
        pages={
            "layer0.key": torch.zeros((2, 128 * 512), dtype=torch.uint8),
            "layer0.value_lo": torch.zeros((2, 128 * 256), dtype=torch.uint8),
        },
    )
    g4_buffers = {}
    g4_parsed = _assert_selene_plan_invariants(
        gemma4_contract.prepare({}, g4_buffers, g4_pool, vocabulary=262144),
        g4_pool,
        g4_buffers,
    )
    g4_key = {(f.buffer, f.offset): f.encoding for f in g4_parsed.cache.codec_layout.fields}
    assert g4_key[("cache.layer0.key", 0)] == E.FP8_PAGE_512
    assert g4_key[("cache.layer0.value_lo", 0)] == E.BYTES

    # 5. inkling2 (passes CONTINUATION_STATE inside regions!)
    ink_layout = StateLayout.from_specs([
        ("layer0.key", (256, 2, 256), torch.float8_e4m3fn),
        ("layer1.key", (128 * 512,), torch.uint8),
        ("draft0.key", (128 * 512,), torch.uint8),
        ("draft.rnn_context", (4096,), torch.bfloat16),
        ("last_hidden", (4096,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
    ])
    ink_pool = SimpleNamespace(
        layout=ink_layout,
        pages={
            "layer1.key": torch.zeros((2, 128 * 512), dtype=torch.uint8),
            "draft0.key": torch.zeros((2, 128 * 512), dtype=torch.uint8),
        },
    )
    ink_buffers = {"state_pool": torch.zeros((2, ink_layout.row_bytes), dtype=torch.uint8)}
    ink_parsed = _assert_selene_plan_invariants(
        inkling2_contract.prepare({}, ink_buffers, ink_pool, vocabulary=131072, vision=False),
        ink_pool,
        ink_buffers,
    )
    ink_key = {(f.buffer, f.offset): f.encoding for f in ink_parsed.cache.codec_layout.fields}
    assert ink_key[("cache.layer1.key", 0)] == E.FP8_PAGE_512
    assert ink_key[("cache.draft0.key", 0)] == E.FP8_PAGE_512
    assert ink_key[("state_pool", ink_layout.region("draft0.key").offset)] == E.FP8_PAGE_512

    # 6. inkling2_parallax (passes CONTINUATION_STATE inside regions!)
    px_layout = StateLayout.from_specs([
        ("layer0.kv", (64 * 8 * 2 * 128,), torch.uint8),
        ("draft.rnn_context", (4096,), torch.bfloat16),
        ("last_hidden", (4096,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
    ])
    px_pool = SimpleNamespace(layout=px_layout, pages={"layer0.kv": torch.zeros((2, 64 * 8 * 2 * 128), dtype=torch.uint8)})
    px_buffers = {"state_pool": torch.zeros((2, px_layout.row_bytes), dtype=torch.uint8)}
    _assert_selene_plan_invariants(
        inkling2_parallax_contract.prepare({}, px_buffers, px_pool, vocabulary=131072, vision=False),
        px_pool,
        px_buffers,
    )

    # 7. mimo_v2
    mm_layout = StateLayout.from_specs([
        ("layer0.key", (128, 2, 256), torch.float8_e4m3fn),
        ("layer1.key", (128 * 512,), torch.uint8),
        ("last_hidden", (4096,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
    ])
    mm_pool = SimpleNamespace(layout=mm_layout)
    mm_buffers = {}
    mm_regions = [c.history_region(mm_buffers, "cache.layer1.key", torch.zeros((2, 128 * 512), dtype=torch.uint8), wire.PAGED_KEY_VALUE)]
    _assert_selene_plan_invariants(
        mimo_v2_contract.prepare({}, mm_buffers, mm_pool, page_tokens=128, draft_lag=None, regions=mm_regions),
        mm_pool,
        mm_buffers,
    )

    # 8. minimax_m3
    m3_layout = StateLayout.from_specs([
        ("layer0.key", (128 * 512,), torch.uint8),
        ("layer0.index", (128 * 64,), torch.uint8),
        ("last_hidden", (4096,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
    ])
    m3_pool = SimpleNamespace(
        layout=m3_layout,
        pages={
            "layer0.key": torch.zeros((2, 128 * 512), dtype=torch.uint8),
            "layer0.index": torch.zeros((2, 128 * 64), dtype=torch.uint8),
        },
    )
    m3_buffers = {}
    _assert_selene_plan_invariants(
        minimax_m3_contract.prepare({}, m3_buffers, m3_pool, vocabulary=200000, frontend=glm53_contract.FRONTEND),
        m3_pool,
        m3_buffers,
    )

    # 9. muse_spark
    ms_layout = StateLayout.from_specs([
        ("layer0.key", (128, 2, 256), torch.float8_e4m3fn),
        ("layer1.key", (128 * 512,), torch.uint8),
        ("last_hidden", (4096,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
    ])
    ms_pool = SimpleNamespace(layout=ms_layout, pages={"layer1.key": torch.zeros((2, 128 * 512), dtype=torch.uint8)})
    ms_buffers = {}
    _assert_selene_plan_invariants(
        muse_spark_contract.prepare({}, ms_buffers, ms_pool, vocabulary=131072),
        ms_pool,
        ms_buffers,
    )

    # 10. nemotron_h (BF16 .recurrent must map to BFLOAT16, NOT FLOAT32_MATRIX_128)
    nh_layout = StateLayout.from_specs([
        ("layer0.convolution", (3, 4096), torch.bfloat16),
        ("layer0.recurrent", (32, 128, 128), torch.bfloat16),
        ("layer1.key", (128 * 512,), torch.uint8),
        ("last_hidden", (4096,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
    ])
    nh_pool = SimpleNamespace(layout=nh_layout, pages={"layer1.key": torch.zeros((2, 128 * 512), dtype=torch.uint8)})
    nh_buffers = {}
    nh_parsed = _assert_selene_plan_invariants(
        nemotron_h_contract.prepare({}, nh_buffers, nh_pool, vocabulary=131072),
        nh_pool,
        nh_buffers,
    )
    nh_key = {(f.buffer, f.offset): f.encoding for f in nh_parsed.cache.codec_layout.fields}
    assert nh_key[("state_pool", nh_layout.region("layer0.recurrent").offset)] == E.BFLOAT16
    assert nh_key[("state_pool", nh_layout.region("layer0.convolution").offset)] == E.BFLOAT16
    assert nh_key[("cache.layer1.key", 0)] == E.FP8_PAGE_512

    # 11. step5
    s5_layout = StateLayout.from_specs([
        ("layer0.key", (128, 2, 192), torch.float8_e4m3fn),
        ("layer1.key", (128 * 2 * 192,), torch.uint8),
        ("layer1.index", (16 * 128,), torch.uint8),
        ("last_hidden", (4096,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
    ])
    s5_pool = SimpleNamespace(
        layout=s5_layout,
        pages={
            "layer1.key": torch.zeros((2, 128 * 2 * 192), dtype=torch.uint8),
            "layer1.index": torch.zeros((2, 16 * 128), dtype=torch.uint8),
        },
    )
    s5_buffers = {}
    _assert_selene_plan_invariants(
        step5_contract.prepare({}, s5_buffers, s5_pool, vocabulary=128000, mtp=False),
        s5_pool,
        s5_buffers,
    )


@pytest.mark.parametrize(
    "world_size,expected_kv_encoding",
    [
        (1, c.CodecEncoding.BYTES),
        (2, c.CodecEncoding.FP8_PAGE_512),
        (4, c.CodecEncoding.BYTES),
    ],
)
def test_inkling2_dspark_real_layout_codec_encodings(tmp_path, world_size, expected_kv_encoding):
    from pathlib import Path
    from hyperflare_recipes.recipes.inkling2 import pool
    from hyperflare_recipes.recipes.inkling2.config import ModelConfig

    E = c.CodecEncoding
    fixtures = Path(__file__).parent / "fixtures"
    (tmp_path / "config.json").write_text((fixtures / "inkling2_mini_config.json").read_text())
    (tmp_path / "hf_quant_config.json").write_text((fixtures / "inkling2_mini_quant_config.json").read_text())
    config = ModelConfig.load(tmp_path)
    cache_text = config.text.cache_config
    geom = pool.RankGeometry.of(cache_text, world_size)
    layout = pool.continuation_layout(cache_text, geom, config.draft)
    pages = {
        name: torch.zeros((2, *shape), dtype=torch.uint8)
        for name, shape in pool.page_specs(cache_text, geom, config.draft)
    }
    fake_pool = SimpleNamespace(layout=layout, pages=pages)
    buffers = {"state_pool": torch.zeros((2, layout.row_bytes), dtype=torch.uint8)}
    parsed = _assert_selene_plan_invariants(
        inkling2_contract.prepare(
            {}, buffers, fake_pool, vocabulary=config.text.valid_vocabulary, vision=False, drafting=True,
        ),
        fake_pool,
        buffers,
    )
    by_key = {(f.buffer, f.offset): f for f in parsed.cache.codec_layout.fields}

    for layer in range(config.draft.layers):
        for kind in ("key", "value"):
            name = f"draft{layer}.{kind}"
            region = layout.region(name)
            state_entry = by_key[("state_pool", region.offset)]
            assert state_entry.length == region.nbytes
            assert state_entry.encoding == expected_kv_encoding
            if layer in config.draft.local_layers:
                assert region.dtype == torch.float8_e4m3fn
                assert region.shape == (config.draft.window, geom.kv_heads, geom.head_dim)
            else:
                assert region.dtype == torch.uint8
                assert region.nbytes == geom.page_bytes
                plane_entry = by_key[(f"cache.{name}", 0)]
                assert plane_entry.length == geom.page_bytes
                assert plane_entry.encoding == expected_kv_encoding

    rnn_region = layout.region("draft.rnn_context")
    assert by_key[("state_pool", rnn_region.offset)].encoding == E.BFLOAT16
    assert inkling2_contract.checkpoint_encoding("other.key", torch.uint8, (128 * 512,)) == E.BYTES
    assert inkling2_contract.checkpoint_encoding("cache.draft1.key", torch.uint8, (128 * 1024,)) == E.BYTES


@pytest.mark.parametrize("world_size", [1, 2])
@pytest.mark.parametrize("kv_dtype", ["fp8", "bf16"])
def test_muse_glimmer_codec_layout(world_size, kv_dtype):
    """Muse-Glimmer TP1/TP2 x FP8/BF16 layout, pinning TP2 draft0.{key,value} -> FP8_PAGE_512."""
    E = c.CodecEncoding
    kv_heads = 2 // world_size
    draft_kv_heads = 8 // world_size
    itemsize = 2 if kv_dtype == "bf16" else 1
    window_dtype = torch.bfloat16 if kv_dtype == "bf16" else torch.float8_e4m3fn
    page_bytes = 128 * kv_heads * 128 * itemsize

    layout = StateLayout.from_specs([
        ("layer0.key", (2048, kv_heads, 128), window_dtype),
        ("layer0.value", (2048, kv_heads, 128), window_dtype),
        ("layer3.key", (page_bytes,), torch.uint8),
        ("layer3.value", (page_bytes,), torch.uint8),
        ("draft0.key", (2048, draft_kv_heads, 128), torch.float8_e4m3fn),
        ("draft0.value", (2048, draft_kv_heads, 128), torch.float8_e4m3fn),
        ("last_hidden", (6656,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
    ])
    pool = SimpleNamespace(
        layout=layout,
        pages={
            "layer3.key": torch.zeros((2, page_bytes), dtype=torch.uint8),
            "layer3.value": torch.zeros((2, page_bytes), dtype=torch.uint8),
        },
    )
    buffers = {"state_pool": torch.zeros((2, layout.row_bytes), dtype=torch.uint8)}
    parsed = _assert_selene_plan_invariants(
        muse_glimmer_contract.prepare({}, buffers, pool, vocabulary=202048, kv_dtype=kv_dtype),
        pool,
        buffers,
    )
    by_key = {(f.buffer, f.offset): f.encoding for f in parsed.cache.codec_layout.fields}

    expected_window = E.BFLOAT16 if kv_dtype == "bf16" else E.BYTES
    expected_page = E.BFLOAT16 if kv_dtype == "bf16" else E.BYTES
    assert by_key[("state_pool", layout.region("layer0.key").offset)] == expected_window
    assert by_key[("state_pool", layout.region("layer0.value").offset)] == expected_window
    assert by_key[("cache.layer3.key", 0)] == expected_page
    assert by_key[("cache.layer3.value", 0)] == expected_page
    expected_draft = E.FP8_PAGE_512 if world_size == 2 else E.BYTES
    assert by_key[("state_pool", layout.region("draft0.key").offset)] == expected_draft
    assert by_key[("state_pool", layout.region("draft0.value").offset)] == expected_draft
