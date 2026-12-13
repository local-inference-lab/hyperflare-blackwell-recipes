# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU admission and validation tests for PreparedImageSlidingAttention."""

from __future__ import annotations

import pytest
import torch

from hyperflare_recipes.components import image_sliding_attention as module
from hyperflare_recipes.components.image_sliding_attention import (
    PreparedImageSlidingAttention,
    compute_image_sliding_spans,
)


def _valid_operands(page_size: int = 128):
    tokens = 64
    q = torch.zeros((tokens, 16, 256), dtype=torch.bfloat16)
    k_cache = torch.zeros((2, page_size, 8, 256), dtype=torch.float8_e4m3fn)
    v_cache = torch.zeros_like(k_cache)
    page_table = torch.zeros((1, 2), dtype=torch.int32)
    positions = torch.arange(tokens, dtype=torch.int64)
    image_span_end = torch.full((tokens,), -1, dtype=torch.int32)
    row_request = torch.zeros((tokens,), dtype=torch.int32)
    output = torch.empty_like(q)
    return q, k_cache, v_cache, page_table, positions, image_span_end, row_request, output


def test_image_sliding_attention_rejects_unaligned_page_size():
    args = _valid_operands(page_size=48)
    with pytest.raises(ValueError, match="32-aligned paged K/V caches"):
        PreparedImageSlidingAttention(*args, window=1024, session=None, workspace=None, name="bad_page")


def test_image_sliding_attention_validates_softmax_scale_and_descales():
    args = _valid_operands()
    for bad_scale in (0.0, -1.0, float("inf"), float("nan"), True, "1.0"):
        with pytest.raises(ValueError, match="softmax_scale"):
            PreparedImageSlidingAttention(
                *args, window=1024, softmax_scale=bad_scale, session=None, workspace=None, name="bad_scale"
            )
    for bad_descale in (
        torch.ones((2,), dtype=torch.float32),
        torch.ones((1,), dtype=torch.bfloat16),
    ):
        with pytest.raises(ValueError, match="k_descale"):
            PreparedImageSlidingAttention(
                *args, window=1024, k_descale=bad_descale, session=None, workspace=None, name="bad_k_descale"
            )
        with pytest.raises(ValueError, match="v_descale"):
            PreparedImageSlidingAttention(
                *args, window=1024, v_descale=bad_descale, session=None, workspace=None, name="bad_v_descale"
            )


def test_image_sliding_attention_validates_metadata_dtypes_and_zero_tokens():
    q, k_cache, v_cache, page_table, positions, image_span_end, row_request, output = _valid_operands()
    empty_q = torch.zeros((0, 16, 256), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="positive contiguous BF16 query"):
        PreparedImageSlidingAttention(
            empty_q, k_cache, v_cache, page_table, positions[:0], image_span_end[:0], row_request[:0],
            torch.empty_like(empty_q), window=1024, session=None, workspace=None, name="empty_q",
        )
    with pytest.raises(ValueError, match="invalid metadata shapes or dtypes"):
        PreparedImageSlidingAttention(
            q, k_cache, v_cache, page_table.to(torch.int64), positions, image_span_end, row_request, output,
            window=1024, session=None, workspace=None, name="bad_pt",
        )
    with pytest.raises(ValueError, match="invalid metadata shapes or dtypes"):
        PreparedImageSlidingAttention(
            q, k_cache, v_cache, page_table, positions, image_span_end.to(torch.int64), row_request, output,
            window=1024, session=None, workspace=None, name="bad_span",
        )
    with pytest.raises(ValueError, match="invalid metadata shapes or dtypes"):
        PreparedImageSlidingAttention(
            q, k_cache, v_cache, page_table, positions, image_span_end, row_request.to(torch.int64), output,
            window=1024, session=None, workspace=None, name="bad_req",
        )
    with pytest.raises(ValueError, match="invalid metadata shapes or dtypes"):
        PreparedImageSlidingAttention(
            q, k_cache, v_cache, page_table, positions.to(torch.int32), image_span_end, row_request, output,
            window=1024, session=None, workspace=None, name="bad_pos_dtype",
        )
    for field_name, bad_kwargs in (
        ("positions", {"positions": torch.arange(q.shape[0] * 2, dtype=torch.int64)[::2]}),
        ("image_span_end", {"image_span_end": torch.full((q.shape[0] * 2,), -1, dtype=torch.int32)[::2]}),
        ("row_request", {"row_request": torch.zeros((q.shape[0] * 2,), dtype=torch.int32)[::2]}),
    ):
        args = dict(
            q=q, k_cache=k_cache, v_cache=v_cache, page_table=page_table,
            positions=positions, image_span_end=image_span_end, row_request=row_request, output=output,
        )
        args.update(bad_kwargs)
        with pytest.raises(ValueError, match="invalid metadata shapes or dtypes"):
            PreparedImageSlidingAttention(
                **args, window=1024, session=None, workspace=None, name=f"noncontig_{field_name}",
            )
    with pytest.raises(ValueError, match="32-aligned paged K/V caches"):
        PreparedImageSlidingAttention(
            q, k_cache[:0], v_cache[:0], page_table, positions, image_span_end, row_request, output,
            window=1024, session=None, workspace=None, name="zero_pages",
        )


def test_image_sliding_attention_functional_validates_runtime_operands(monkeypatch):
    from types import SimpleNamespace

    finalizers = []
    monkeypatch.setattr(module, "native_plan", lambda **kwargs: SimpleNamespace(handle=1, request=lambda **kw: None))
    monkeypatch.setattr(module, "declare", lambda session, requests: None)
    monkeypatch.setattr(module, "register_finalizer", lambda session, fn: finalizers.append(fn))

    q, k_cache, v_cache, page_table, positions, image_span_end, row_request, output = _valid_operands()
    op = PreparedImageSlidingAttention(
        q, k_cache, v_cache, page_table, positions, image_span_end, row_request, output,
        window=1024, session=object(), workspace=None, name="func_validate",
    ).functional(session=object(), k_cache=None, v_cache=None)
    assert len(finalizers) == 1
    finalizers[0]()

    base = dict(
        q=q, output=output, k_cache=k_cache, v_cache=v_cache,
        page_table=page_table, positions=positions,
        image_span_end=image_span_end, row_request=row_request,
    )
    for missing in ("q", "output", "k_cache", "v_cache", "page_table", "positions", "image_span_end", "row_request"):
        bad = dict(base)
        bad[missing] = None
        with pytest.raises(ValueError, match="requires all operands"):
            op(**bad)

    for bad_q in (
        dict(q=q[:32]),
        dict(q=q.float()),
        dict(q=torch.zeros((q.shape[0], q.shape[1], q.shape[2] * 2), dtype=torch.bfloat16)[:, :, ::2]),
        dict(output=output.float()),
    ):
        with pytest.raises(ValueError, match="query/output differs"):
            op(**{**base, **bad_q})

    for bad_cache in (
        dict(k_cache=k_cache[:1]),
        dict(k_cache=k_cache.bfloat16()),
        dict(v_cache=torch.zeros((2, 128, 8, 512), dtype=torch.float8_e4m3fn)[:, :, :, ::2]),
    ):
        with pytest.raises(ValueError, match="caches differ"):
            op(**{**base, **bad_cache})

    for bad_meta in (
        dict(page_table=page_table.to(torch.int64)),
        dict(page_table=torch.zeros((1, 4), dtype=torch.int32)[:, ::2]),
        dict(positions=positions.to(torch.int32)),
        dict(positions=torch.arange(q.shape[0] * 2, dtype=torch.int64)[::2]),
        dict(image_span_end=image_span_end[:32]),
        dict(row_request=row_request.to(torch.int64)),
    ):
        with pytest.raises(ValueError, match="metadata differs"):
            op(**{**base, **bad_meta})


def test_compute_image_sliding_spans_handles_single_and_multi_token_runs():
    img_tok = 258880
    span_one_img, req_one_img = compute_image_sliding_spans(
        torch.tensor([img_tok], dtype=torch.int64),
        torch.tensor([7], dtype=torch.int64),
        torch.tensor([0, 1], dtype=torch.int32),
        img_tok,
    )
    assert torch.equal(span_one_img, torch.tensor([8], dtype=torch.int32))
    assert torch.equal(req_one_img, torch.tensor([0], dtype=torch.int32))

    span_one_text, req_one_text = compute_image_sliding_spans(
        torch.tensor([5], dtype=torch.int64),
        torch.tensor([7], dtype=torch.int64),
        torch.tensor([0, 1], dtype=torch.int32),
        img_tok,
    )
    assert torch.equal(span_one_text, torch.tensor([-1], dtype=torch.int32))
    assert torch.equal(req_one_text, torch.tensor([0], dtype=torch.int32))

    span_multi, req_multi = compute_image_sliding_spans(
        torch.tensor([10, img_tok, img_tok, img_tok, 11, img_tok, 0], dtype=torch.int64),
        torch.tensor([4, 5, 6, 7, 8, 2, -1], dtype=torch.int64),
        torch.tensor([0, 5, 6], dtype=torch.int32),
        img_tok,
    )
    assert torch.equal(span_multi, torch.tensor([-1, 8, 8, 8, -1, 3, -1], dtype=torch.int32))
    assert torch.equal(req_multi, torch.tensor([0, 0, 0, 0, 0, 1, -1], dtype=torch.int32))

    # Zero-length middle request (duplicate cu_seqlens boundary [0, 5, 5, 6]) assigns req=2 to token 5.
    span_empty_req, req_empty_req = compute_image_sliding_spans(
        torch.tensor([10, img_tok, img_tok, img_tok, 11, img_tok, 0], dtype=torch.int64),
        torch.tensor([4, 5, 6, 7, 8, 2, -1], dtype=torch.int64),
        torch.tensor([0, 5, 5, 6], dtype=torch.int32),
        img_tok,
    )
    assert torch.equal(span_empty_req, torch.tensor([-1, 8, 8, 8, -1, 3, -1], dtype=torch.int32))
    assert torch.equal(req_empty_req, torch.tensor([0, 0, 0, 0, 0, 2, -1], dtype=torch.int32))


def test_image_sliding_mask_matches_transformers_create_masks_for_vision_model():
    gemma4_cfg = pytest.importorskip("transformers.models.gemma4.configuration_gemma4")
    gemma4_mod = pytest.importorskip("transformers.models.gemma4.modeling_gemma4")

    sliding_window = 1024
    img_tok = 258880
    seq = 1200
    token_ids = torch.full((seq,), 5, dtype=torch.int64)
    token_ids[10:1130] = img_tok  # 1120-token image > sliding_window (1024).
    positions = torch.arange(seq, dtype=torch.int64)
    spans, _ = compute_image_sliding_spans(
        token_ids,
        positions,
        torch.tensor([0, seq], dtype=torch.int32),
        img_tok,
    )

    q = positions[:, None]
    k = positions[None, :]
    in_image = k < spans[:, None]
    ours = ((k <= q) | in_image) & (k > q - sliding_window)

    cfg = gemma4_cfg.Gemma4TextConfig(
        sliding_window=sliding_window,
        hidden_size=128,
        num_hidden_layers=2,
        layer_types=["sliding_attention", "full_attention"],
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=32,
        _attn_implementation="eager",
    )
    mm = (token_ids == img_tok).to(torch.long).unsqueeze(0)
    blocks = gemma4_mod.get_block_sequence_ids_for_mask(mm, device="cpu")
    masks = gemma4_mod.create_masks_for_vision_model(
        cfg,
        torch.zeros((1, seq, 128), dtype=torch.float32),
        None,
        None,
        positions.unsqueeze(0),
        blocks,
    )
    hf_allowed = masks["sliding_attention"][0, 0] == 0
    assert torch.equal(ours, hf_allowed)
