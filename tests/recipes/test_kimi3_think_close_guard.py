# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit, Triton-kernel, and CLI contract tests for XTML Think-Close Guard."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.recipes.kimi3.think_close_guard import (
    BASE_VOCAB_LIMIT,
    KimiThinkCloseCompletionHook,
    SEC_ENVELOPE,
    SEC_PROMPT,
    SEC_RESPONSE,
    SEC_THINK,
    SEC_TOOLS,
    ST_THINK_CLOSE_GUARD_BIT,
    TC_CLEAN_ALWAYS,
    TC_CLEAN_DOT,
    TC_KEEP_CLEAN,
    TC_LINE_KEEP_INDENT,
    TC_LINE_LIST_NUM,
    TC_LINE_RESET,
    TC_LINE_START,
    TC_NOT_CLEAN,
    THINK_CLOSE_STATE_REGION,
    THINK_CLOSE_STATE_ROW_BYTES,
    TOK_CLOSE,
    TOK_END_OF_MSG,
    TOK_OPEN,
    TOK_RESPONSE,
    TOK_SEP,
    TOK_THINK,
    TOK_TOOLS,
    ThinkCloseGuardWeights,
    advance_think_close,
    apply_think_close_guard_slots,
    apply_think_close_guard_verify,
    build_think_close_lut,
    classify_think_close_token,
    commit_think_close_speculative,
    think_close_fsm_scan_py,
    think_close_fsm_step_py,
    utf8_transition_mode,
    validate_think_close_config,
)
from ignition.components.state import StateLayout, StateStorage
from ignition.errors import UsageError

VOCAB_SIZE = 163840

# Synthetic vocabulary entries anchored at Kimi XTML token IDs plus test tokens.
_SYNTH_TOKENS: dict[int, bytes] = {
    1: b" word",
    2: b" and",
    3: b".",
    4: b"!",
    5: b"?",
    6: b"\n",
    7: b"  ",
    8: b"2",
    9: b")",
    10: b'"',
    11: b"```",
    12: b"..",
    13: b"/. ",
    14: b"::",
    15: b":",
    16: b"foo.",
    17: b"\n2.",
    18: "。".encode("utf-8"),
    19: "ก".encode("utf-8"),          # Thai (periodless)
    20: "ກ".encode("utf-8"),          # Lao (periodless)
    21: "ཀ".encode("utf-8"),          # Tibetan (periodless)
    22: "က".encode("utf-8"),          # Myanmar (periodless)
    23: "ក".encode("utf-8"),          # Khmer (periodless)
    24: b"\xeb",                      # 3-byte Hangul lead byte (rem -> 2)
    25: b"\x88",                      # UTF-8 continuation byte (rem -> rem - 1)
    26: b"\x84",                      # UTF-8 continuation byte (rem -> rem - 1)
    27: b"\xeb\x88",                  # 2 of 3 UTF-8 bytes (rem -> 1)
    28: b"\xf0\x9f",                  # 2 of 4 UTF-8 bytes (rem -> 2)
    29: b"\x98\x80",                  # 2 UTF-8 continuation bytes (rem -> max(rem - 2, 0))
    30: b" serial=0",
    31: b" ok.",
    TOK_RESPONSE: b"response",
    TOK_TOOLS: b"tools",
    TOK_THINK: b"think",
}


def _write_synthetic_checkpoint(tmp_path: Path, *, bad_special: bool = False, bad_think_id: bool = False) -> Path:
    lines = []
    for tid, raw in sorted(_SYNTH_TOKENS.items()):
        if bad_think_id and tid == TOK_THINK:
            raw = b"not_think"
        lines.append(f"{base64.b64encode(raw).decode('ascii')} {tid}")
    (tmp_path / "tiktoken.model").write_text("\n".join(lines) + "\n", encoding="utf-8")
    decoder = {
        str(TOK_END_OF_MSG): {"content": "<|end_of_msg|>", "special": True},
        str(TOK_OPEN): {"content": "<|open|>", "special": True},
        str(TOK_CLOSE): {"content": "<|wrong|>" if bad_special else "<|close|>", "special": True},
        str(TOK_SEP): {"content": "<|sep|>", "special": True},
    }
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"added_tokens_decoder": decoder}),
        encoding="utf-8",
    )
    return tmp_path


def _make_fake_requests(
    capacity: int = 4,
    *,
    device: torch.device | str = "cpu",
    status: list[int] | None = None,
    generation: list[int] | None = None,
    generated: list[int] | None = None,
    max_new: list[int] | None = None,
):
    return SimpleNamespace(
        capacity=capacity,
        generation=torch.tensor(generation or [1] * capacity, dtype=torch.int64, device=device),
        status=torch.tensor(status or [1] * capacity, dtype=torch.int32, device=device),
        generated_tokens=torch.tensor(generated or [0] * capacity, dtype=torch.int64, device=device),
        max_new_tokens=torch.tensor(max_new or [64] * capacity, dtype=torch.int64, device=device),
    )


def _make_pool(slots: int = 6, device: torch.device | str = "cpu") -> StateStorage:
    layout = StateLayout.from_specs((
        ("last_hidden", (16,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
        (THINK_CLOSE_STATE_REGION, (1,), torch.int32),
    ))
    return StateStorage.allocate(layout, slots, device)


def test_token_classification_and_utf8_modes():
    def parts(raw: bytes) -> tuple[int, int, int]:
        v = classify_think_close_token(raw)
        assert (v & 0x80) == 0
        return v & 3, (v >> 2) & 3, (v >> 4) & 7

    assert parts(b".") == (TC_CLEAN_DOT, TC_LINE_RESET, 0)
    assert parts(b"foo.") == (TC_CLEAN_ALWAYS, TC_LINE_RESET, 0)
    assert parts(b"!") == (TC_CLEAN_ALWAYS, TC_LINE_RESET, 0)
    assert parts("。".encode("utf-8")) == (TC_CLEAN_ALWAYS, TC_LINE_RESET, 0)
    assert parts(b"```") == (TC_CLEAN_ALWAYS, TC_LINE_RESET, 0)
    assert parts(b")") == (TC_KEEP_CLEAN, TC_LINE_RESET, 0)
    assert parts(b'"') == (TC_KEEP_CLEAN, TC_LINE_RESET, 0)
    assert parts(b"\n") == (TC_KEEP_CLEAN, TC_LINE_START, 0)
    assert parts(b"  ") == (TC_NOT_CLEAN, TC_LINE_KEEP_INDENT, 0)
    assert parts(b"2") == (TC_NOT_CLEAN, TC_LINE_LIST_NUM, 0)
    assert parts(b"\n2.") == (TC_NOT_CLEAN, TC_LINE_RESET, 0)
    assert parts(b"..") == (TC_NOT_CLEAN, TC_LINE_RESET, 0)
    assert parts(b"::") == (TC_NOT_CLEAN, TC_LINE_RESET, 0)
    assert parts(b":") == (TC_CLEAN_ALWAYS, TC_LINE_RESET, 0)
    assert parts(b"foo. ") == (TC_NOT_CLEAN, TC_LINE_RESET, 0)
    for periodless in ("ก", "ກ", "ཀ", "က", "ក"):
        assert parts(periodless.encode("utf-8"))[0] == TC_CLEAN_ALWAYS

    assert utf8_transition_mode(b"abc") == 0
    assert utf8_transition_mode(b"\xeb\x88") == 1
    assert utf8_transition_mode(b"\xeb") == 2
    assert utf8_transition_mode(b"\xf0") == 3
    assert utf8_transition_mode(b"\x88") == 4
    assert utf8_transition_mode(b"\x98\x80") == 5
    assert parts(b"\xeb") == (TC_NOT_CLEAN, TC_LINE_RESET, 2)


def test_checkpoint_loading_and_validation(tmp_path):
    snap = _write_synthetic_checkpoint(tmp_path)
    weights = ThinkCloseGuardWeights.from_checkpoint(snap, "cpu", vocab_size=VOCAB_SIZE, min_tokens=192, penalty=-10.0)
    assert weights.lut.dtype == torch.uint8
    assert tuple(weights.lut.shape) == (VOCAB_SIZE,)
    assert int(torch.count_nonzero(weights.lut[BASE_VOCAB_LIMIT:]).item()) == 0
    assert int(torch.count_nonzero(weights.lut & 0x80).item()) == 0
    ident = weights.identity_dict()
    assert ident["enabled"] is True
    assert ident["target_token_id"] == TOK_CLOSE
    assert ident["min_tokens"] == 192
    assert ident["penalty"] == -10.0

    bad_dir1 = tmp_path / "bad_special"
    bad_dir1.mkdir()
    _write_synthetic_checkpoint(bad_dir1, bad_special=True)
    with pytest.raises(ValueError, match="<\\|close\\|>"):
        ThinkCloseGuardWeights.from_checkpoint(bad_dir1, "cpu", vocab_size=VOCAB_SIZE)

    bad_dir2 = tmp_path / "bad_think"
    bad_dir2.mkdir()
    _write_synthetic_checkpoint(bad_dir2, bad_think_id=True)
    with pytest.raises(ValueError, match="think"):
        ThinkCloseGuardWeights.from_checkpoint(bad_dir2, "cpu", vocab_size=VOCAB_SIZE)

    for bad_min in (0, -1, 512, True):
        with pytest.raises(ValueError):
            validate_think_close_config(bad_min, -10.0)
    for bad_pen in (0.0, 1.0, -100.5, float("nan"), float("-inf"), False):
        with pytest.raises(ValueError):
            validate_think_close_config(192, bad_pen)


def test_xtml_fsm_sections_list_items_and_utf8_boundaries(tmp_path):
    snap = _write_synthetic_checkpoint(tmp_path)
    lut = build_think_close_lut(snap, VOCAB_SIZE, "cpu").numpy().tobytes()
    min_tok = 8

    # Initial prompt state -> enter SEC_THINK.
    open_think = [TOK_OPEN, TOK_THINK, TOK_SEP]
    st = think_close_fsm_scan_py(0, open_think, lut, min_tokens=min_tok)
    assert (st & 7) == SEC_THINK
    assert (st & ST_THINK_CLOSE_GUARD_BIT) == 0

    # Short (< min_tok) mid-sentence reasoning stays unguarded on UTF-8 boundaries.
    st_short = think_close_fsm_scan_py(st, [1, 2, 1], lut, min_tokens=min_tok)
    assert ((st_short >> 9) & 511) == 3
    assert (st_short & ST_THINK_CLOSE_GUARD_BIT) == 0

    # Short (< min_tok) mid-UTF-8 character IS guarded immediately until completed.
    st_mid_utf8 = think_close_fsm_scan_py(st, [24], lut, min_tokens=min_tok)
    assert ((st_mid_utf8 >> 7) & 3) == 2
    assert (st_mid_utf8 & ST_THINK_CLOSE_GUARD_BIT) != 0
    st_mid_utf8_2 = think_close_fsm_step_py(st_mid_utf8, 25, lut, min_tokens=min_tok)
    assert ((st_mid_utf8_2 >> 7) & 3) == 1
    assert (st_mid_utf8_2 & ST_THINK_CLOSE_GUARD_BIT) != 0
    st_done_utf8 = think_close_fsm_step_py(st_mid_utf8_2, 26, lut, min_tokens=min_tok)
    assert ((st_done_utf8 >> 7) & 3) == 0
    assert (st_done_utf8 & ST_THINK_CLOSE_GUARD_BIT) == 0

    # Long (>= min_tok) mid-sentence reasoning is guarded; clean '.' + wrappers unguards it.
    st_long_mid = think_close_fsm_scan_py(st, [1] * 8 + [30, 2], lut, min_tokens=min_tok)
    assert (st_long_mid & ST_THINK_CLOSE_GUARD_BIT) != 0
    st_long_clean = think_close_fsm_scan_py(st_long_mid, [3, 9, 10, 6], lut, min_tokens=min_tok)
    assert (st_long_clean & ST_THINK_CLOSE_GUARD_BIT) == 0

    # Numbered list header `.\n  2.` MUST remain guarded (not treated as sentence termination).
    st_list_dot = think_close_fsm_scan_py(st_long_clean, [7, 8, 3], lut, min_tokens=min_tok)
    assert (st_list_dot & ST_THINK_CLOSE_GUARD_BIT) != 0
    # Fused `\n2.` is also guarded.
    st_fused_list = think_close_fsm_scan_py(st_long_clean, [17], lut, min_tokens=min_tok)
    assert (st_fused_list & ST_THINK_CLOSE_GUARD_BIT) != 0

    # Periodless script character at >= min_tok marks clean.
    st_thai = think_close_fsm_step_py(st_long_mid, 19, lut, min_tokens=min_tok)
    assert (st_thai & ST_THINK_CLOSE_GUARD_BIT) == 0

    # Saturation at 511 tokens must not spill into think_clean bit 18.
    st_sat = think_close_fsm_scan_py(st, [1] * 600, lut, min_tokens=min_tok)
    assert ((st_sat >> 9) & 511) == 511
    assert ((st_sat >> 18) & 1) == 0
    assert (st_sat & ST_THINK_CLOSE_GUARD_BIT) != 0

    # Literal <|open|> inside SEC_THINK does not disrupt SEC_THINK or its closing tag.
    st_nested_open = think_close_fsm_scan_py(st_long_mid, [TOK_OPEN, TOK_RESPONSE, TOK_SEP, 2], lut, min_tokens=min_tok)
    assert (st_nested_open & 7) == SEC_THINK
    assert (st_nested_open & ST_THINK_CLOSE_GUARD_BIT) != 0

    # Close think -> ENVELOPE -> RESPONSE (unguarded even with quoted <|open|>think<|sep|>).
    st_env = think_close_fsm_scan_py(st_nested_open, [TOK_CLOSE, TOK_THINK, TOK_SEP], lut, min_tokens=min_tok)
    assert (st_env & 7) == SEC_ENVELOPE
    assert (st_env & ST_THINK_CLOSE_GUARD_BIT) == 0

    st_resp = think_close_fsm_scan_py(
        st_env,
        [TOK_OPEN, TOK_RESPONSE, TOK_SEP, TOK_OPEN, TOK_THINK, TOK_SEP] + [2] * 12,
        lut,
        min_tokens=min_tok,
    )
    assert (st_resp & 7) == SEC_RESPONSE
    assert (st_resp & ST_THINK_CLOSE_GUARD_BIT) == 0

    # Close response -> open tools -> quoted <|open|>think<|sep|> stays in SEC_TOOLS.
    st_tools = think_close_fsm_scan_py(
        st_resp,
        [TOK_CLOSE, TOK_RESPONSE, TOK_SEP, TOK_OPEN, TOK_TOOLS, TOK_SEP, TOK_OPEN, TOK_THINK, TOK_SEP] + [2] * 12,
        lut,
        min_tokens=min_tok,
    )
    assert (st_tools & 7) == SEC_TOOLS
    assert (st_tools & ST_THINK_CLOSE_GUARD_BIT) == 0

    # <|end_of_msg|> resets cleanly to SEC_PROMPT.
    st_reset = think_close_fsm_step_py(st_long_mid, TOK_END_OF_MSG, lut, min_tokens=min_tok)
    assert (st_reset & 7) == SEC_PROMPT
    assert st_reset == 0


def test_cpu_prefill_decode_resume_and_speculative_paths(tmp_path):
    snap = _write_synthetic_checkpoint(tmp_path)
    guard = ThinkCloseGuardWeights.from_checkpoint(snap, "cpu", vocab_size=VOCAB_SIZE, min_tokens=4, penalty=-10.0)
    lut_bytes = guard.lut.numpy().tobytes()

    pool = _make_pool(slots=6, device="cpu")
    tc_state = pool.region(THINK_CLOSE_STATE_REGION)
    assert tc_state.stride(0) == pool.layout.row_bytes // 4
    assert tc_state.stride(0) > 1

    # 1. Chunked prefill matches single-chunk prefill bit-exact, and leaves null row 0 untouched.
    prompt = [TOK_OPEN, TOK_THINK, TOK_SEP, 1, 2, 1, 30, 2]
    advance_think_close(
        torch.tensor(prompt[:4], dtype=torch.int64),
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([4], dtype=torch.int32),
        torch.tensor([1], dtype=torch.int64),
        tc_state,
        pool.memory_capacity,
        guard,
        rows=1,
        tokens=8,
    )
    advance_think_close(
        torch.tensor(prompt[4:], dtype=torch.int64),
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([4], dtype=torch.int32),
        torch.tensor([1], dtype=torch.int64),
        tc_state,
        pool.memory_capacity,
        guard,
        rows=1,
        tokens=8,
    )
    expected = think_close_fsm_scan_py(0, prompt, lut_bytes, min_tokens=4)
    assert int(tc_state[1, 0].item()) == expected
    assert (expected & ST_THINK_CLOSE_GUARD_BIT) != 0
    assert int(tc_state[0, 0].item()) == 0

    # Out-of-bounds state_row and null row 0 are ignored.
    advance_think_close(
        torch.tensor(prompt, dtype=torch.int64),
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([len(prompt)], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int64),
        tc_state,
        pool.memory_capacity,
        guard,
        rows=1,
        tokens=8,
    )
    assert int(tc_state[0, 0].item()) == 0

    # 2. Multi-row advance handles packed prefill/decode rows independently and skips length=0.
    tc_state[2, 0] = expected
    advance_think_close(
        torch.tensor([3, 2], dtype=torch.int64),
        torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([1, 2], dtype=torch.int64),
        tc_state,
        pool.memory_capacity,
        guard,
        rows=2,
        tokens=2,
    )
    assert int(tc_state[1, 0].item()) == expected  # length=0 -> untouched
    expected_row2 = think_close_fsm_step_py(expected, 2, lut_bytes, min_tokens=4)
    assert int(tc_state[2, 0].item()) == expected_row2

    # 3. Continuation row snapshot/restore byte copy preserves bit 30.
    pool.backing[4].copy_(pool.backing[1])
    assert int(tc_state[4, 0].item()) == expected

    # 4. Slots guard (generation + resume) modifies ONLY TOK_CLOSE on active guarded rows, preserving -0.0.
    vocab_slice = 32
    vocab_offset = TOK_CLOSE - 10
    logits = torch.full((3, vocab_slice), -0.0, dtype=torch.bfloat16)
    logits[:, 10] = torch.tensor([2.5, 2.5, 2.5], dtype=torch.bfloat16)
    orig_bits = logits.view(torch.int16).clone()

    reqs = _make_fake_requests(capacity=4, status=[1, 1, 2, 1], generation=[5, 5, 5, 5])
    # Row 0: guarded (state_row 1), Row 1: unguarded (state_row 3 = 0), Row 2: finished status=2.
    apply_think_close_guard_slots(
        logits,
        tc_state,
        pool.memory_capacity,
        guard,
        reqs,
        torch.tensor([1, 3, 4], dtype=torch.int64),
        torch.tensor([0, 1, 2], dtype=torch.int32),
        torch.tensor([5, 5, 5], dtype=torch.int64),
        torch.tensor([3], dtype=torch.int32),
        sample_enabled=torch.tensor([1, 1, 1], dtype=torch.int32),
        index_state_by_slot=False,
        vocab_offset=vocab_offset,
    )
    assert float(logits[0, 10].item()) == pytest.approx(-7.5)
    assert float(logits[1, 10].item()) == pytest.approx(2.5)
    assert float(logits[2, 10].item()) == pytest.approx(2.5)
    # Every non-TOK_CLOSE element (including signed -0.0) is bit-exact untouched.
    mod_bits = logits.view(torch.int16)
    mask = torch.ones_like(mod_bits, dtype=torch.bool)
    mask[0, 10] = False
    assert torch.equal(mod_bits[mask], orig_bits[mask])

    # Resume path (index_state_by_slot=True) using request_state_rows [capacity, 8].
    req_state_rows = torch.zeros((4, 8), dtype=torch.int64)
    req_state_rows[1, 0] = 4  # restored guarded snapshot row
    resume_logits = torch.zeros((2, vocab_slice), dtype=torch.bfloat16)
    resume_logits[:, 10] = 1.0
    apply_think_close_guard_slots(
        resume_logits,
        tc_state,
        pool.memory_capacity,
        guard,
        reqs,
        req_state_rows,
        torch.tensor([1, 0], dtype=torch.int32),
        torch.tensor([5, 5], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int32),  # only row 0 live
        index_state_by_slot=True,
        vocab_offset=vocab_offset,
    )
    assert float(resume_logits[0, 10].item()) == pytest.approx(-9.0)
    assert float(resume_logits[1, 10].item()) == pytest.approx(1.0)

    # 5. Verify + speculative commit across dense, compact (sample_indices), and partial acceptance.
    # Start row 0 in SEC_THINK with 3 tokens (clean=0). Candidates: [2 (4th -> guard), 3 ('.' -> clean), 6 ('\n' -> clean), 8 ('2' -> guard), 3 ('.' after '2' -> guard!)].
    st3 = think_close_fsm_scan_py(0, [TOK_OPEN, TOK_THINK, TOK_SEP, 1, 2, 1], lut_bytes, min_tokens=4)
    tc_state[5, 0] = st3
    candidates = torch.tensor([[2, 3, 6, 8, 3], [2, 2, 2, 2, 2]], dtype=torch.int64)
    verify_logits = torch.full((2, 5, vocab_slice), 3.0, dtype=torch.bfloat16)
    apply_think_close_guard_verify(
        verify_logits,
        tc_state,
        pool.memory_capacity,
        guard,
        torch.tensor([5, 1], dtype=torch.int64),
        candidates,
        torch.tensor([5, 0], dtype=torch.int32),  # row 1 inactive
        torch.tensor([2], dtype=torch.int32),
        width=5,
        vocab_offset=vocab_offset,
    )
    # Expected per-col guard on row 0: [True, False, False, True, True]; row 1: all False.
    expected_row0 = [-7.0, 3.0, 3.0, -7.0, -7.0]
    assert [float(verify_logits[0, c, 10].item()) for c in range(5)] == pytest.approx(expected_row0)
    assert [float(verify_logits[1, c, 10].item()) for c in range(5)] == pytest.approx([3.0] * 5)

    # Compact verify layout with sample_indices (inactive row 1 mapped to 0 must NOT touch row 0!).
    compact_logits = torch.full((5, vocab_slice), 3.0, dtype=torch.bfloat16)
    sample_indices = torch.tensor([0, 1, 2, 3, 4, 0, 0, 0, 0, 0], dtype=torch.int64)
    apply_think_close_guard_verify(
        compact_logits,
        tc_state,
        pool.memory_capacity,
        guard,
        torch.tensor([5, 1], dtype=torch.int64),
        candidates,
        torch.tensor([5, 0], dtype=torch.int32),
        torch.tensor([2], dtype=torch.int32),
        width=5,
        sample_indices=sample_indices,
        vocab_offset=vocab_offset,
    )
    assert [float(compact_logits[c, 10].item()) for c in range(5)] == pytest.approx(expected_row0)

    # Sharded vocab_offset that does NOT own TOK_CLOSE performs zero writes.
    other_shard = torch.full((2, 5, vocab_slice), 3.0, dtype=torch.bfloat16)
    apply_think_close_guard_verify(
        other_shard,
        tc_state,
        pool.memory_capacity,
        guard,
        torch.tensor([5, 1], dtype=torch.int64),
        candidates,
        torch.tensor([5, 5], dtype=torch.int32),
        torch.tensor([2], dtype=torch.int32),
        width=5,
        vocab_offset=0,
    )
    assert torch.equal(other_shard, torch.full_like(other_shard, 3.0))

    # Partial commit (emitted_count=3 on row 0, 0 on row 1) advances only 3 tokens.
    before_row1 = int(tc_state[1, 0].item())
    commit_think_close_speculative(
        tc_state,
        pool.memory_capacity,
        guard,
        torch.tensor([5, 1], dtype=torch.int64),
        candidates,
        torch.tensor([3, 0], dtype=torch.int32),
        width=5,
    )
    assert int(tc_state[5, 0].item()) == think_close_fsm_scan_py(st3, [2, 3, 6], lut_bytes, min_tokens=4)
    assert int(tc_state[1, 0].item()) == before_row1


def test_triton_kernels_interpret_parity(tmp_path):
    """Run all four @triton.jit kernels directly under TRITON_INTERPRET=1 against Python reference."""
    snap = _write_synthetic_checkpoint(tmp_path)
    script = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from hyperflare_recipes.recipes.kimi3.think_close_guard import (
    THINK_CLOSE_STATE_REGION,
    TOK_CLOSE,
    TOK_OPEN,
    TOK_SEP,
    TOK_THINK,
    ThinkCloseGuardWeights,
    _think_close_fsm_advance_kernel,
    _think_close_fsm_commit_speculative_kernel,
    _think_close_guard_slots_kernel,
    _think_close_guard_verify_kernel,
    think_close_fsm_scan_py,
)
from ignition.components.state import StateLayout, StateStorage

guard = ThinkCloseGuardWeights.from_checkpoint({str(snap)!r}, "cpu", vocab_size=163840, min_tokens=4, penalty=-10.0)
lut_bytes = guard.lut_bytes
layout = StateLayout.from_specs((
    ("last_hidden", (16,), torch.bfloat16),
    ("consumed_tokens", (1,), torch.int64),
    (THINK_CLOSE_STATE_REGION, (1,), torch.int32),
))
pool = StateStorage.allocate(layout, 6, "cpu")
tc_state = pool.region(THINK_CLOSE_STATE_REGION)

# 1. Unified advance kernel: chunked 1-row prefill + multi-row packed prefill/decode
prompt = [TOK_OPEN, TOK_THINK, TOK_SEP, 1, 2, 1, 30, 2]
for chunk in (prompt[:4], prompt[4:]):
    _think_close_fsm_advance_kernel[(1,)](
        torch.tensor(chunk, dtype=torch.int64),
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([len(chunk)], dtype=torch.int32),
        torch.tensor([1], dtype=torch.int64),
        tc_state,
        pool.memory_capacity,
        guard.lut,
        tc_state.stride(0),
        ROWS=1,
        TOKENS=8,
        VOCAB_SIZE=163840,
        THINK_MIN_TOKENS=4,
    )
expected = think_close_fsm_scan_py(0, prompt, lut_bytes, min_tokens=4)
assert int(tc_state[1, 0].item()) == expected
assert int(tc_state[0, 0].item()) == 0

# 2. Multi-row advance (decode / packed prefill)
tc_state[2, 0] = expected
_think_close_fsm_advance_kernel[(2,)](
    torch.tensor([3, 2], dtype=torch.int64),
    torch.tensor([0, 1], dtype=torch.int32),
    torch.tensor([1, 1], dtype=torch.int32),
    torch.tensor([1, 2], dtype=torch.int64),
    tc_state,
    pool.memory_capacity,
    guard.lut,
    tc_state.stride(0),
    ROWS=2,
    TOKENS=2,
    VOCAB_SIZE=163840,
    THINK_MIN_TOKENS=4,
)
assert int(tc_state[1, 0].item()) == think_close_fsm_scan_py(expected, [3], lut_bytes, min_tokens=4)
assert int(tc_state[2, 0].item()) == think_close_fsm_scan_py(expected, [2], lut_bytes, min_tokens=4)

# 3. Slots kernel (FP32 exact parity, both generation and resume indexing)
vocab_offset = TOK_CLOSE - 10
logits = torch.full((2, 32), 2.25, dtype=torch.float32)
_think_close_guard_slots_kernel[(2,)](
    logits, tc_state, pool.memory_capacity,
    torch.tensor([1, 2], dtype=torch.int64),
    torch.tensor([0, 1], dtype=torch.int32),
    torch.tensor([7, 7], dtype=torch.int64),
    torch.tensor([2], dtype=torch.int32),
    torch.tensor([7, 7, 0, 0], dtype=torch.int64),
    torch.tensor([1, 1, 0, 0], dtype=torch.int32),
    torch.tensor([0, 0, 0, 0], dtype=torch.int64),
    torch.tensor([16, 16, 16, 16], dtype=torch.int64),
    torch.tensor([1, 1], dtype=torch.int32),
    logits.stride(0), tc_state.stride(0), 1, vocab_offset,
    VOCAB_SLICE=32, CAPACITY=4, CLOSE_TOKEN_ID=TOK_CLOSE, RUNNING=1,
    HAS_SAMPLE_ENABLED=True, INDEX_STATE_BY_SLOT=False, THINK_CLOSE_PENALTY=-10.0,
)
assert float(logits[0, 10].item()) == 2.25       # row 0 ended on '.' -> clean
assert float(logits[1, 10].item()) == -7.75      # row 1 ended on ' and' -> guarded
assert float(logits[1, 9].item()) == 2.25

# 4. Verify kernel (compact sample_indices with list marker `.\\n2.`)
st3 = think_close_fsm_scan_py(0, [TOK_OPEN, TOK_THINK, TOK_SEP, 1, 2, 1], lut_bytes, min_tokens=4)
tc_state[3, 0] = st3
cands = torch.tensor([[2, 3, 6, 8, 3], [2, 2, 2, 2, 2]], dtype=torch.int64)
v_logits = torch.full((5, 32), 4.0, dtype=torch.float32)
si = torch.tensor([0, 1, 2, 3, 4, 0, 0, 0, 0, 0], dtype=torch.int64)
_think_close_guard_verify_kernel[(2,)](
    v_logits, tc_state, pool.memory_capacity, guard.lut,
    torch.tensor([3, 2], dtype=torch.int64),
    cands,
    torch.tensor([5, 0], dtype=torch.int32),
    torch.tensor([2], dtype=torch.int32),
    si,
    v_logits.stride(0), tc_state.stride(0), cands.stride(0), vocab_offset,
    LOGITS_ROWS=5, VOCAB_SLICE=32, BATCH=2, WIDTH=5, VOCAB_SIZE=163840,
    CLOSE_TOKEN_ID=TOK_CLOSE, THINK_MIN_TOKENS=4, THINK_CLOSE_PENALTY=-10.0,
    USE_SAMPLE_INDICES=True,
)
assert [float(v_logits[c, 10].item()) for c in range(5)] == [-6.0, 4.0, 4.0, -6.0, -6.0]

# 5. Speculative commit kernel (partial emit=3)
_think_close_fsm_commit_speculative_kernel[(2,)](
    tc_state, pool.memory_capacity, guard.lut,
    torch.tensor([3, 2], dtype=torch.int64),
    cands,
    torch.tensor([3, 0], dtype=torch.int32),
    tc_state.stride(0), cands.stride(0),
    BATCH=2, WIDTH=5, VOCAB_SIZE=163840, THINK_MIN_TOKENS=4,
)
assert int(tc_state[3, 0].item()) == think_close_fsm_scan_py(st3, [2, 3, 6], lut_bytes, min_tokens=4)
"""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "TRITON_INTERPRET": "1"}
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"TRITON_INTERPRET failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


@pytest.mark.parametrize("alias", ["kimi-k3", "kimi-k3.1-pro"])
def test_kimi_cli_and_rank_costs_think_close_guard(alias):
    from ignition.cli import parse_args, preparation
    from ignition.parameters import ParameterContext, ParameterScope
    from hyperflare_recipes.recipes import recipes, resolve

    model = resolve(alias)
    world_size = 16

    # Default (disabled): zero impact on costs, manifest, reproduction args, or status.
    args_off = parse_args(["export", alias], recipes=recipes())
    params_off = preparation.resolve_parameters(model, args_off)
    assert params_off.think_close_guard.enabled is False
    ctx_off = ParameterContext(recipe=model.recipe, checkpoint=model.checkpoint,
                               world_size=world_size, root=params_off)
    base_costs = model.recipe.costs(world_size, params_off.speculation, model.checkpoint)
    assert params_off.adjust_rank_costs(base_costs, ctx_off) == base_costs
    assert params_off.think_close_guard.manifest_parameters(ctx_off) == []
    assert params_off.think_close_guard.reproduction_args(ctx_off) == []
    assert params_off.think_close_guard.status_parts(ctx_off) == []

    # Enabled with defaults.
    args_on = parse_args(["export", alias, "--think-close-guard"], recipes=recipes())
    params_on = preparation.resolve_parameters(model, args_on)
    ctx_on = ParameterContext(recipe=model.recipe, checkpoint=model.checkpoint,
                              world_size=world_size, root=params_on)
    params_on.validate(ctx_on)
    assert params_on.think_close_guard.enabled is True
    assert params_on.think_close_guard.effective_min_tokens == 192
    assert params_on.think_close_guard.effective_penalty == -10.0
    guarded_costs = params_on.adjust_rank_costs(base_costs, ctx_on)
    assert guarded_costs.state_row_bytes == base_costs.state_row_bytes + THINK_CLOSE_STATE_ROW_BYTES
    assert guarded_costs.page_bytes == base_costs.page_bytes
    mp = dict((k, (scope, val)) for k, scope, val in params_on.think_close_guard.manifest_parameters(ctx_on))
    assert mp["think_close_guard"] == (ParameterScope.TARGET_WEIGHT, True)
    assert mp["think_close_min_tokens"] == (ParameterScope.DEPLOYMENT, 192)
    assert mp["think_close_penalty"] == (ParameterScope.DEPLOYMENT, -10.0)
    assert params_on.think_close_guard.reproduction_args(ctx_on) == ["--think-close-guard"]

    # Enabled with custom min_tokens and penalty.
    args_custom = parse_args(
        ["export", alias, "--think-close-guard", "--think-close-min-tokens", "128", "--think-close-penalty", "-8.5"],
        recipes=recipes(),
    )
    params_custom = preparation.resolve_parameters(model, args_custom)
    ctx_custom = ParameterContext(recipe=model.recipe, checkpoint=model.checkpoint,
                                  world_size=world_size, root=params_custom)
    params_custom.validate(ctx_custom)
    assert params_custom.think_close_guard.reproduction_args(ctx_custom) == [
        "--think-close-guard", "--think-close-min-tokens", "128", "--think-close-penalty", "-8.5",
    ]

    # Dependent options without --think-close-guard are rejected.
    for bad_argv in (
        ["export", alias, "--think-close-min-tokens", "128"],
        ["export", alias, "--think-close-penalty", "-8.0"],
        ["export", alias, "--think-close-guard", "--think-close-min-tokens", "0"],
        ["export", alias, "--think-close-guard", "--think-close-min-tokens", "512"],
        ["export", alias, "--think-close-guard", "--think-close-penalty", "0.0"],
        ["export", alias, "--think-close-guard", "--think-close-penalty", "2.0"],
        ["export", alias, "--think-close-guard", "--think-close-penalty", "-120.0"],
    ):
        args_bad = parse_args(bad_argv, recipes=recipes())
        with pytest.raises(UsageError):
            preparation.resolve_parameters(model, args_bad)


def test_kimi3_continuation_layout_state_row_bytes_match():
    from hyperflare_recipes.recipes.kimi3.config import ModelConfig
    from hyperflare_recipes.recipes.kimi3.pool import continuation_layout

    kda_layers = [i + 1 for i in range(93) if (i + 1) % 4 != 0 and i != 92]
    cfg = ModelConfig(
        text={
            "hidden_size": 7168,
            "vocab_size": VOCAB_SIZE,
            "num_hidden_layers": 93,
            "num_attention_heads": 64,
            "linear_attn_config": {"num_heads": 96, "kda_layers": kda_layers},
        },
        vision={},
    )
    base_layout = continuation_layout(cfg, 16, think_close_guard=False)
    guarded_layout = continuation_layout(cfg, 16, think_close_guard=True)
    assert guarded_layout.row_bytes - base_layout.row_bytes == THINK_CLOSE_STATE_ROW_BYTES
    region = guarded_layout.region(THINK_CLOSE_STATE_REGION)
    assert region.shape == (1,) and region.dtype == torch.int32


def test_missing_tokenizer_config_fails_closed(tmp_path):
    snap = _write_synthetic_checkpoint(tmp_path)
    (snap / "tokenizer_config.json").unlink()
    with pytest.raises(FileNotFoundError, match="tokenizer_config.json"):
        ThinkCloseGuardWeights.from_checkpoint(snap, "cpu", vocab_size=VOCAB_SIZE)


def test_weight_container_declare_weights_and_declared_views(tmp_path):
    from dataclasses import dataclass
    from ignition.preparation.rebuild_manifest import CONTAINER_FIELDS, declare_weights, declared_views

    @dataclass
    class _FakeWeights:
        think_close_guard: ThinkCloseGuardWeights

    key = f"{ThinkCloseGuardWeights.__module__}.{ThinkCloseGuardWeights.__qualname__}"
    assert CONTAINER_FIELDS.get(key) == ("lut",)
    snap = _write_synthetic_checkpoint(tmp_path)
    guard = ThinkCloseGuardWeights.from_checkpoint(snap, "cpu", vocab_size=VOCAB_SIZE, min_tokens=4, penalty=-10.0)
    weights = _FakeWeights(think_close_guard=guard)
    decl = declare_weights(weights, components=("think_close_guard",))
    views = {
        name: (tensor, group)
        for name, _owner, tensor, group, _storage in declared_views(decl)
    }
    assert "weights.think_close_guard.lut" in views
    lut_tensor, group = views["weights.think_close_guard.lut"]
    assert lut_tensor is guard.lut
    assert group == "misc"
    assert lut_tensor.shape == (VOCAB_SIZE,)
    assert lut_tensor.dtype == torch.uint8


def test_completion_hook_uses_reserved_region_and_multi_row_prefill(tmp_path):
    """KimiThinkCloseCompletionHook caches reserved_region at construction and handles multi-row prefill."""
    snap = _write_synthetic_checkpoint(tmp_path)
    guard = ThinkCloseGuardWeights.from_checkpoint(snap, "cpu", vocab_size=VOCAB_SIZE, min_tokens=4, penalty=-10.0)
    layout = StateLayout.from_specs((
        ("last_hidden", (16,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
        (THINK_CLOSE_STATE_REGION, (1,), torch.int32),
    ))
    small_pool = StateStorage.allocate(layout, 4, "cpu")
    reserved_pool = StateStorage.allocate(layout, 10, "cpu")
    region_calls = []

    class _GrowablePool:
        def __init__(self):
            self.memory_capacity = torch.tensor([10], dtype=torch.int64)

        def region(self, name):
            region_calls.append(("region", name))
            return small_pool.region(name)

        def reserved_region(self, name):
            region_calls.append(("reserved_region", name))
            return reserved_pool.region(name)

    KimiThinkCloseCompletionHook(guard, _GrowablePool())
    assert region_calls == [("reserved_region", THINK_CLOSE_STATE_REGION)]

    # Multi-row prefill targeting state_rows 6 and 8 (both > initial backing 4) succeeds with zero extra region lookups.
    prompt_a = [TOK_OPEN, TOK_THINK, TOK_SEP, 1, 2, 1, 30, 2]  # guarded
    prompt_b = [TOK_OPEN, TOK_THINK, TOK_SEP, 1, 2, 1, 30, 3]  # ends with '.' -> clean/unguarded
    token_ids = torch.tensor(prompt_a + prompt_b, dtype=torch.int64)
    qsl = torch.tensor([0, len(prompt_a), len(prompt_a) + len(prompt_b)], dtype=torch.int32)
    lengths = torch.tensor([len(prompt_a), len(prompt_b)], dtype=torch.int32)
    state_rows = torch.tensor([6, 8], dtype=torch.int64)
    reqs = _make_fake_requests(capacity=4, status=[1, 1, 1, 1], generation=[1, 1, 1, 1])
    inputs = SimpleNamespace(
        row_slot_ids=torch.tensor([0, 1], dtype=torch.int32),
        row_generations=torch.tensor([1, 1], dtype=torch.int64),
        live_rows=torch.tensor([2], dtype=torch.int32),
        sample_enabled=torch.tensor([1, 1], dtype=torch.int32),
        request_state_rows=torch.tensor([[6], [8], [0], [0]], dtype=torch.int64),
    )
    batch = SimpleNamespace(rows=2, tokens=len(token_ids), requests=reqs, inputs=inputs)
    metadata = SimpleNamespace(token_ids=token_ids, query_start_loc=qsl, lengths=lengths, state_rows=state_rows)

    vocab_offset = TOK_CLOSE - 10
    bound_hook = KimiThinkCloseCompletionHook(guard, _GrowablePool(), vocab_offset=vocab_offset)
    logits = torch.full((2, 32), 2.5, dtype=torch.float32)
    bound_hook.on_generation(metadata, logits, batch=batch, sample=True)
    assert len(region_calls) == 2  # only constructor calls, never per-forward!
    tc_reserved = reserved_pool.region(THINK_CLOSE_STATE_REGION)
    assert int(tc_reserved[6, 0].item()) == think_close_fsm_scan_py(0, prompt_a, guard.lut_bytes, min_tokens=4)
    assert int(tc_reserved[8, 0].item()) == think_close_fsm_scan_py(0, prompt_b, guard.lut_bytes, min_tokens=4)
    assert float(logits[0, 10].item()) == pytest.approx(-7.5)
    assert float(logits[1, 10].item()) == pytest.approx(2.5)

    # PreparedResume path reads restored state without advancing the FSM.
    state_before = int(tc_reserved[6, 0].item())
    resume_logits = torch.full((2, 32), 1.5, dtype=torch.float32)
    bound_hook.on_resume(resume_logits, requests=reqs, inputs=inputs, rows=2)
    assert int(tc_reserved[6, 0].item()) == state_before
    assert float(resume_logits[0, 10].item()) == pytest.approx(-8.5)
    assert float(resume_logits[1, 10].item()) == pytest.approx(1.5)


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="CUDA think-close guard parity test requires FLARE_RUN_CUDA_TESTS=1",
)
def test_cuda_bf16_bit_exact_parity_and_graph_replay(tmp_path):
    """Layer 2 CUDA test: real Triton compilation, persistent_copy, all 4 kernels, and CUDA Graph replay."""
    snap = _write_synthetic_checkpoint(tmp_path)
    guard = ThinkCloseGuardWeights.from_checkpoint(snap, "cuda", vocab_size=VOCAB_SIZE, min_tokens=4, penalty=-10.0)
    lut_bytes = guard.lut_bytes
    pool = _make_pool(slots=8, device="cuda")
    tc_state = pool.region(THINK_CLOSE_STATE_REGION)

    # 1. Unified advance kernel on multi-row packed prefill + decode
    prompt_a = [TOK_OPEN, TOK_THINK, TOK_SEP, 1, 2, 1, 30, 2]  # guarded
    prompt_b = [TOK_OPEN, TOK_THINK, TOK_SEP, 1, 2, 1, 30, 3]  # clean '.' -> unguarded
    tok_buf = torch.tensor(prompt_a + prompt_b, dtype=torch.int64, device="cuda")
    qsl = torch.tensor([0, len(prompt_a), len(prompt_a) + len(prompt_b)], dtype=torch.int32, device="cuda")
    lengths = torch.tensor([len(prompt_a), len(prompt_b)], dtype=torch.int32, device="cuda")
    state_rows = torch.tensor([1, 2], dtype=torch.int64, device="cuda")
    advance_think_close(
        tok_buf, qsl, lengths, state_rows, tc_state, pool.memory_capacity, guard,
        rows=2, tokens=len(tok_buf),
    )
    exp_a = think_close_fsm_scan_py(0, prompt_a, lut_bytes, min_tokens=4)
    exp_b = think_close_fsm_scan_py(0, prompt_b, lut_bytes, min_tokens=4)
    assert int(tc_state[1, 0].item()) == exp_a
    assert int(tc_state[2, 0].item()) == exp_b

    # 2. Slots kernel: generation (sample_enabled=1/0) and resume (index_state_by_slot=True, sample_enabled=None)
    vocab_offset = TOK_CLOSE - 10
    logits = torch.full((3, 32), -0.0, dtype=torch.bfloat16, device="cuda")
    logits[:, 10] = torch.tensor([2.5, 2.5, 2.5], dtype=torch.bfloat16, device="cuda")
    orig_bits = logits.view(torch.int16).clone()
    reqs = _make_fake_requests(capacity=4, device="cuda")
    apply_think_close_guard_slots(
        logits,
        tc_state,
        pool.memory_capacity,
        guard,
        reqs,
        torch.tensor([1, 2, 1], dtype=torch.int64, device="cuda"),
        torch.tensor([0, 1, 2], dtype=torch.int32, device="cuda"),
        torch.tensor([1, 1, 1], dtype=torch.int64, device="cuda"),
        torch.tensor([3], dtype=torch.int32, device="cuda"),
        sample_enabled=torch.tensor([1, 1, 0], dtype=torch.int32, device="cuda"),
        vocab_offset=vocab_offset,
    )
    assert float(logits[0, 10].item()) == pytest.approx(-7.5)
    assert float(logits[1, 10].item()) == pytest.approx(2.5)
    assert float(logits[2, 10].item()) == pytest.approx(2.5)  # gated off by sample_enabled=0
    mod_bits = logits.view(torch.int16)
    mask = torch.ones_like(mod_bits, dtype=torch.bool)
    mask[0, 10] = False
    assert torch.equal(mod_bits[mask], orig_bits[mask])

    resume_logits = torch.full((2, 32), 1.25, dtype=torch.bfloat16, device="cuda")
    req_state_rows = torch.tensor([[1], [2], [0], [0]], dtype=torch.int64, device="cuda")
    apply_think_close_guard_slots(
        resume_logits,
        tc_state,
        pool.memory_capacity,
        guard,
        reqs,
        req_state_rows,
        torch.tensor([0, 1], dtype=torch.int32, device="cuda"),
        torch.tensor([1, 1], dtype=torch.int64, device="cuda"),
        torch.tensor([2], dtype=torch.int32, device="cuda"),
        sample_enabled=None,
        index_state_by_slot=True,
        vocab_offset=vocab_offset,
    )
    assert float(resume_logits[0, 10].item()) == pytest.approx(-8.75)
    assert float(resume_logits[1, 10].item()) == pytest.approx(1.25)

    # 3. Speculative verify (dense & compact) + commit kernels
    tc_state[3, 0] = exp_a
    cands = torch.tensor([[2, 3, 2], [2, 2, 2]], dtype=torch.int64, device="cuda")
    v_lengths = torch.tensor([3, 2], dtype=torch.int32, device="cuda")
    v_srows = torch.tensor([3, 2], dtype=torch.int64, device="cuda")
    v_live = torch.tensor([2], dtype=torch.int32, device="cuda")
    v_logits = torch.full((2, 3, 32), 3.0, dtype=torch.bfloat16, device="cuda")
    apply_think_close_guard_verify(
        v_logits, tc_state, pool.memory_capacity, guard, v_srows, cands, v_lengths, v_live,
        width=3, sample_indices=None, vocab_offset=vocab_offset,
    )
    # Row 0: c=0 tok=2 (guarded), c=1 tok=3 '.' (clean->unguarded), c=2 tok=2 (guarded)
    assert float(v_logits[0, 0, 10].item()) == pytest.approx(-7.0)
    assert float(v_logits[0, 1, 10].item()) == pytest.approx(3.0)
    assert float(v_logits[0, 2, 10].item()) == pytest.approx(-7.0)
    # Row 1 started at exp_b (clean): c=0 tok=2 (guarded), c=1 tok=2 (guarded), c=2 inactive
    assert float(v_logits[1, 0, 10].item()) == pytest.approx(-7.0)
    assert float(v_logits[1, 1, 10].item()) == pytest.approx(-7.0)
    assert float(v_logits[1, 2, 10].item()) == pytest.approx(3.0)

    emitted = torch.tensor([2, 1], dtype=torch.int32, device="cuda")
    commit_think_close_speculative(
        tc_state, pool.memory_capacity, guard, v_srows, cands, emitted, width=3,
    )
    assert int(tc_state[3, 0].item()) == think_close_fsm_scan_py(exp_a, [2, 3], lut_bytes, min_tokens=4)
    assert int(tc_state[2, 0].item()) == think_close_fsm_scan_py(exp_b, [2], lut_bytes, min_tokens=4)

    # 4. torch.compile + CUDA Graph capture & replay with alternating states
    tc_state[5, 0] = exp_a
    g_tok = torch.tensor([2], dtype=torch.int64, device="cuda")
    g_qsl = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    g_len = torch.tensor([1], dtype=torch.int32, device="cuda")
    g_sr = torch.tensor([5], dtype=torch.int64, device="cuda")
    g_logits = torch.full((1, 32), 2.0, dtype=torch.bfloat16, device="cuda")
    g_slots = torch.tensor([0], dtype=torch.int32, device="cuda")
    g_gens = torch.tensor([1], dtype=torch.int64, device="cuda")
    g_live = torch.tensor([1], dtype=torch.int32, device="cuda")
    g_se = torch.tensor([1], dtype=torch.int32, device="cuda")

    def _step():
        advance_think_close(
            g_tok, g_qsl, g_len, g_sr, tc_state, pool.memory_capacity, guard, rows=1, tokens=1
        )
        apply_think_close_guard_slots(
            g_logits, tc_state, pool.memory_capacity, guard, reqs, g_sr, g_slots, g_gens, g_live,
            sample_enabled=g_se, vocab_offset=vocab_offset,
        )

    compiled_step = torch.compile(_step, fullgraph=True)
    for _ in range(2):
        tc_state[5, 0] = exp_a
        g_logits.fill_(2.0)
        compiled_step()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    tc_state[5, 0] = exp_a
    g_logits.fill_(2.0)
    with torch.cuda.graph(graph):
        compiled_step()

    # Replay 1: body token -> guarded (-8.0)
    tc_state[5, 0] = exp_a
    g_tok.fill_(2)
    g_logits.fill_(2.0)
    graph.replay()
    torch.cuda.synchronize()
    assert float(g_logits[0, 10].item()) == pytest.approx(-8.0)

    # Replay 2: clean period token '.' -> unguarded (2.0)
    tc_state[5, 0] = exp_a
    g_tok.fill_(3)
    g_logits.fill_(2.0)
    graph.replay()
    torch.cuda.synchronize()
    assert float(g_logits[0, 10].item()) == pytest.approx(2.0)
    graph.reset()
