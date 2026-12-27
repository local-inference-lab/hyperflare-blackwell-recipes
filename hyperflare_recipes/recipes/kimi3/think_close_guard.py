# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""XTML reasoning-section premature close-token guard for Kimi K3 and K3.1 recipes.

Tracks each active request's XTML section, UTF-8 multibyte character boundary,
and reasoning sentence-termination state in a single 32-bit integer stored inside
the recipe's ``ContinuationPool`` (``think_close_state`` region). Because the
state lives in the continuation row, ``PreparedStateTransfer`` automatically
zero-initializes it on ``init``, snapshots it to GPU/host prefix caches on
``snapshot``, and restores it on ``restore`` without modifying Helios or
``DeviceRequestState``.

When enabled, a single-element FP32 penalty is added to the target logit of
``<|close|>`` (token ID ``163588``) before sampling or speculative verification
strictly when the request is inside ``<|open|>think<|sep|>`` body tokens and
either:
  - at least ``min_tokens`` reasoning tokens have been emitted without a clean
    sentence or block ending (excluding bare numbered list prefixes such as
    ``2.``), or
  - at least one reasoning token has been emitted and a multibyte UTF-8
    character is incomplete (``utf8_rem != 0``).

All other vocabulary tokens, reasoning segments shorter than ``min_tokens`` on
UTF-8 boundaries, cleanly punctuated reasoning endings, and all prompt,
response, and tool-call positions perform zero logit writes.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from functools import cached_property
import hashlib
import json
import math
from pathlib import Path
import re

from ignition.preparation.persistent import persistent_copy
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor
import torch
import triton
import triton.language as tl

THINK_CLOSE_STATE_REGION = "think_close_state"
# StateLayout aligns each continuation region to 256 bytes.
THINK_CLOSE_STATE_ROW_BYTES = 256

BASE_VOCAB_LIMIT = 163584

# Kimi K3 / K3.1 XTML delimiter and section-name token IDs.
TOK_END_OF_MSG = 163586
TOK_OPEN = 163587
TOK_CLOSE = 163588
TOK_SEP = 163589
TOK_THINK = 39964
TOK_RESPONSE = 12092
TOK_TOOLS = 25385

DEFAULT_THINK_CLOSE_MIN_TOKENS = 192
DEFAULT_THINK_CLOSE_PENALTY = -10.0
MAX_THINK_CLOSE_MIN_TOKENS = 511
MAX_THINK_CLOSE_ABS_PENALTY = 100.0
RUNNING_STATE = 1

# Packed uint8 LUT bits:
#   bits 0..1: clean_kind (0=NOT_CLEAN, 1=CLEAN_ALWAYS, 2=CLEAN_DOT, 3=KEEP_CLEAN)
#   bits 2..3: line_kind  (0=RESET, 1=LINE_START, 2=KEEP_INDENT, 3=LIST_NUM)
#   bits 4..6: utf8_mode  (0..5 remaining continuation byte transition class)
#   bit  7:    reserved (0)
TC_NOT_CLEAN = 0
TC_CLEAN_ALWAYS = 1
TC_CLEAN_DOT = 2
TC_KEEP_CLEAN = 3

TC_LINE_RESET = 0
TC_LINE_START = 1
TC_LINE_KEEP_INDENT = 2
TC_LINE_LIST_NUM = 3

# Packed int32 think_close_state bit layout (zero-initialized = SEC_PROMPT):
#   bits  0..2:  sec (0=PROMPT, 1=THINK, 2=ENVELOPE, 3=RESPONSE, 4=TOOLS)
#   bits  3..6:  tph (0=NONE, 1=OPEN_START, 2=OPEN_THINK, 3=OPEN_RESPONSE,
#                     4=OPEN_TOOLS, 5=OPEN_OTHER, 6=CLOSE_START, 7=CLOSE_THINK,
#                     8=CLOSE_RESPONSE, 9=CLOSE_TOOLS, 10=CLOSE_OTHER)
#   bits  7..8:  utf8_rem (0..3)
#   bits  9..17: think_len_sat (0..511)
#   bit   18:    think_clean (0..1)
#   bit   19:    think_line_start (0..1)
#   bit   20:    think_list_num (0..1)
#   bit   30:    ST_THINK_CLOSE_GUARD_BIT (1 if next <|close|> logit is guarded)
SEC_PROMPT = 0
SEC_THINK = 1
SEC_ENVELOPE = 2
SEC_RESPONSE = 3
SEC_TOOLS = 4

TPH_NONE = 0
TPH_OPEN_START = 1
TPH_OPEN_THINK = 2
TPH_OPEN_RESPONSE = 3
TPH_OPEN_TOOLS = 4
TPH_OPEN_OTHER = 5
TPH_CLOSE_START = 6
TPH_CLOSE_THINK = 7
TPH_CLOSE_RESPONSE = 8
TPH_CLOSE_TOOLS = 9
TPH_CLOSE_OTHER = 10

ST_THINK_CLOSE_GUARD_BIT = 1 << 30
THINK_CLOSE_FSM_LAYOUT_TAG = "xtml-utf8-think-close-v1"

_TC_TERM_PUNCT = frozenset(".!?。！？．؟۔।॥։።။")
_TC_WRAP_CLOSERS = frozenset("\"'`)]”’」』】》）］*$")
_TC_STANDALONE_CLOSERS = frozenset("}:")
_TC_BAD_BEFORE_DOT = frozenset("([{/\\+-=&|,;:^_.")
_TC_BAD_BEFORE_COLON = frozenset("([{/\\+-=&|,;:^_?.")
_TC_ASCII_LIST_NUM_RE = re.compile(r"[ \t]*[0-9]{1,3}", re.ASCII)
_TC_FUSED_LIST_DOT_RE = re.compile(r"[ \t]*\n+[ \t]*[0-9]{1,3}\.", re.ASCII)


def _utf8_step_bytes(rem: int, raw: bytes) -> int:
    """Advance UTF-8 remaining-continuation-byte counter (0..3) over raw token bytes."""
    r = int(rem)
    for b in raw:
        if 0x80 <= b <= 0xBF:
            r = r - 1 if r > 0 else 0
        elif b < 0x80:
            r = 0
        elif 0xC2 <= b <= 0xDF:
            r = 1
        elif 0xE0 <= b <= 0xEF:
            r = 2
        elif 0xF0 <= b <= 0xF4:
            r = 3
        else:
            r = 0
    return r


def utf8_transition_mode(raw: bytes) -> int:
    """Return the exact 3-bit UTF-8 transition function index (0..5) for raw token bytes."""
    fn = tuple(_utf8_step_bytes(r, raw) for r in range(4))
    if fn == (0, 0, 0, 0):
        return 0
    if fn == (1, 1, 1, 1):
        return 1
    if fn == (2, 2, 2, 2):
        return 2
    if fn == (3, 3, 3, 3):
        return 3
    if fn == (0, 0, 1, 2):
        return 4
    if fn == (0, 0, 0, 1):
        return 5
    raise ValueError(f"unexpected UTF-8 transition function {fn} for bytes {raw.hex()}")


def _is_periodless_script_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        (0x0E00 <= cp <= 0x0E7F)    # Thai
        or (0x0E80 <= cp <= 0x0EFF)  # Lao
        or (0x0F00 <= cp <= 0x0FFF)  # Tibetan
        or (0x1000 <= cp <= 0x109F)  # Myanmar
        or (0x1780 <= cp <= 0x17FF)  # Khmer
    )


def classify_think_close_token(raw: bytes) -> int:
    """Classify one vocabulary token's raw bytes into a packed uint8 LUT entry.

    Bit layout:
      - bits 0..1: clean_kind (0=NOT_CLEAN, 1=CLEAN_ALWAYS, 2=CLEAN_DOT, 3=KEEP_CLEAN)
      - bits 2..3: line_kind  (0=RESET, 1=LINE_START, 2=KEEP_INDENT, 3=LIST_NUM)
      - bits 4..6: utf8_mode  (0..5)
      - bit  7:    0 (reserved)
    """
    utf8_bits = (utf8_transition_mode(raw) & 7) << 4
    try:
        s = raw.decode("utf-8")
    except UnicodeDecodeError:
        return TC_NOT_CLEAN | (TC_LINE_RESET << 2) | utf8_bits
    if not s:
        return TC_NOT_CLEAN | (TC_LINE_RESET << 2) | utf8_bits

    if s.endswith("\n") or s.endswith("\r"):
        line_kind = TC_LINE_START
    elif all(c in " \t" for c in s):
        line_kind = TC_LINE_KEEP_INDENT
    elif _TC_ASCII_LIST_NUM_RE.fullmatch(s):
        line_kind = TC_LINE_LIST_NUM
    else:
        line_kind = TC_LINE_RESET

    if s == ".":
        return TC_CLEAN_DOT | (line_kind << 2) | utf8_bits
    if all(c in "\r\n" for c in s):
        return TC_KEEP_CLEAN | (line_kind << 2) | utf8_bits
    if all(c in " \t" for c in s) or s[-1] in " \t":
        return TC_NOT_CLEAN | (line_kind << 2) | utf8_bits

    core = s.rstrip("\r\n")
    if not core:
        return TC_KEEP_CLEAN | (line_kind << 2) | utf8_bits

    if "```" in core and core.strip(" \t").rstrip("`") == "":
        return TC_CLEAN_ALWAYS | (line_kind << 2) | utf8_bits
    if all(c in _TC_WRAP_CLOSERS for c in core):
        return TC_KEEP_CLEAN | (line_kind << 2) | utf8_bits
    if _TC_FUSED_LIST_DOT_RE.fullmatch(core):
        return TC_NOT_CLEAN | (line_kind << 2) | utf8_bits
    if _is_periodless_script_char(core[-1]):
        return TC_CLEAN_ALWAYS | (line_kind << 2) | utf8_bits

    stripped = core.rstrip("".join(_TC_WRAP_CLOSERS))
    if not stripped:
        return TC_KEEP_CLEAN | (line_kind << 2) | utf8_bits

    last = stripped[-1]
    if last == ".":
        clean_kind = TC_NOT_CLEAN if (len(stripped) >= 2 and stripped[-2] in _TC_BAD_BEFORE_DOT) else TC_CLEAN_ALWAYS
    elif last in _TC_TERM_PUNCT:
        clean_kind = TC_CLEAN_ALWAYS
    elif last in _TC_STANDALONE_CLOSERS:
        clean_kind = (
            TC_NOT_CLEAN
            if (last == ":" and len(stripped) >= 2 and stripped[-2] in _TC_BAD_BEFORE_COLON)
            else TC_CLEAN_ALWAYS
        )
    elif stripped.endswith("```"):
        clean_kind = TC_CLEAN_ALWAYS
    else:
        clean_kind = TC_NOT_CLEAN

    return clean_kind | (line_kind << 2) | utf8_bits


def _validate_kimi_xtml_tokens(snapshot: Path, base_tokens: dict[int, bytes], vocab_size: int) -> None:
    expected_words = {
        TOK_THINK: b"think",
        TOK_RESPONSE: b"response",
        TOK_TOOLS: b"tools",
    }
    for tid, expected in expected_words.items():
        actual = base_tokens.get(tid)
        if actual != expected:
            raise ValueError(
                f"think-close guard requires Kimi XTML token {expected.decode('ascii')!r} at ID {tid}, "
                f"got {actual!r}"
            )
    cfg_path = snapshot / "tokenizer_config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"think-close guard requires {cfg_path}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    decoder = cfg.get("added_tokens_decoder") or {}
    expected_special = {
        TOK_END_OF_MSG: "<|end_of_msg|>",
        TOK_OPEN: "<|open|>",
        TOK_CLOSE: "<|close|>",
        TOK_SEP: "<|sep|>",
    }
    for tid, expected_text in expected_special.items():
        entry = decoder.get(str(tid))
        actual_text = entry.get("content") if isinstance(entry, dict) else None
        if actual_text != expected_text:
            raise ValueError(
                f"think-close guard requires Kimi XTML delimiter {expected_text!r} at ID {tid}, "
                f"got {actual_text!r}"
            )
    if vocab_size <= TOK_SEP:
        raise ValueError(f"think-close guard requires vocab_size > {TOK_SEP}, got {vocab_size}")


def build_think_close_lut_py(snapshot: Path | str, vocab_size: int) -> list[int]:
    """Build deterministic uint8[vocab_size] combined Think-Close + UTF-8 LUT from tiktoken.model."""
    snap = Path(snapshot)
    tik_path = snap / "tiktoken.model"
    if not tik_path.is_file():
        raise FileNotFoundError(f"think-close guard requires {tik_path}")
    lut = [0] * int(vocab_size)
    base_tokens: dict[int, bytes] = {}
    with tik_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().split()
            if len(parts) != 2:
                continue
            tid = int(parts[1])
            if not (0 <= tid < min(int(vocab_size), BASE_VOCAB_LIMIT)):
                continue
            raw = base64.b64decode(parts[0], validate=True)
            if tid in (TOK_THINK, TOK_RESPONSE, TOK_TOOLS):
                base_tokens[tid] = raw
            lut[tid] = classify_think_close_token(raw)
    _validate_kimi_xtml_tokens(snap, base_tokens, int(vocab_size))
    return lut


def build_think_close_lut(snapshot: Path | str, vocab_size: int, device: torch.device | str) -> torch.Tensor:
    """Build GPU or CPU uint8[vocab_size] combined Think-Close + UTF-8 LUT."""
    return torch.tensor(build_think_close_lut_py(snapshot, vocab_size), dtype=torch.uint8, device=device).contiguous()


def validate_think_close_config(min_tokens: int, penalty: float) -> tuple[int, float]:
    """Validate and canonicalize ``(min_tokens, penalty)``."""
    if type(min_tokens) is not int or not (1 <= min_tokens <= MAX_THINK_CLOSE_MIN_TOKENS):
        raise ValueError(
            f"think_close_min_tokens must be an integer in [1, {MAX_THINK_CLOSE_MIN_TOKENS}], got {min_tokens!r}"
        )
    if type(penalty) is bool or not isinstance(penalty, (int, float)):
        raise ValueError(f"think_close_penalty must be a finite negative float, got {penalty!r}")
    pen = float(penalty)
    if (
        not math.isfinite(pen)
        or pen >= 0.0
        or pen < -MAX_THINK_CLOSE_ABS_PENALTY
        or not math.isfinite(float(torch.tensor(pen, dtype=torch.bfloat16).item()))
    ):
        raise ValueError(
            f"think_close_penalty must be finite BF16 in [-{MAX_THINK_CLOSE_ABS_PENALTY}, 0.0), got {penalty!r}"
        )
    return min_tokens, pen


@weight_container(("lut",))
@dataclass(frozen=True)
class ThinkCloseGuardWeights:
    """Persistent device LUT and configuration for XTML reasoning close-token suppression."""

    lut: torch.Tensor  # uint8 [vocab_size]
    min_tokens: int
    penalty: float
    lut_sha256: str
    tiktoken_sha256: str
    close_token_id: int = TOK_CLOSE

    @cached_property
    def lut_bytes(self) -> bytes:
        return self.lut.detach().cpu().numpy().tobytes()

    @classmethod
    def from_checkpoint(
        cls,
        snapshot: Path | str,
        device: torch.device | str,
        *,
        vocab_size: int,
        min_tokens: int = DEFAULT_THINK_CLOSE_MIN_TOKENS,
        penalty: float = DEFAULT_THINK_CLOSE_PENALTY,
    ) -> ThinkCloseGuardWeights:
        min_tokens, pen = validate_think_close_config(min_tokens, penalty)
        snap = Path(snapshot)
        tik_path = snap / "tiktoken.model"
        if not tik_path.is_file():
            raise FileNotFoundError(f"checkpoint tiktoken.model not found: {tik_path}")
        tik_sha = hashlib.sha256(tik_path.read_bytes()).hexdigest()

        cpu_lut = build_think_close_lut(snap, vocab_size, "cpu")
        if vocab_size > BASE_VOCAB_LIMIT and int(torch.count_nonzero(cpu_lut[BASE_VOCAB_LIMIT:]).item()) != 0:
            raise ValueError(f"think_close_lut[{BASE_VOCAB_LIMIT}:] special tokens must be zero")
        if int(torch.count_nonzero(cpu_lut & 0x80).item()) != 0:
            raise ValueError("think_close_lut reserved bit 7 must be zero")
        lut_sha = hashlib.sha256(cpu_lut.numpy().tobytes()).hexdigest()

        dev = torch.device(device)
        staged = cpu_lut.to(device=dev).contiguous()
        dev_lut = persistent_copy(staged) if dev.type == "cuda" else staged
        if dev.type == "cuda":
            record_numeric_tensor(dev_lut)
        return cls(
            lut=dev_lut,
            min_tokens=min_tokens,
            penalty=pen,
            lut_sha256=lut_sha,
            tiktoken_sha256=tik_sha,
            close_token_id=TOK_CLOSE,
        )

    def identity_dict(self) -> dict[str, object]:
        return {
            "enabled": True,
            "target_token_id": self.close_token_id,
            "min_tokens": self.min_tokens,
            "penalty": self.penalty,
            "lut_sha256": self.lut_sha256,
            "tiktoken_sha256": self.tiktoken_sha256,
            "fsm_layout": THINK_CLOSE_FSM_LAYOUT_TAG,
        }


def think_close_fsm_step_py(
    state: int,
    tok: int,
    lut: list[int] | bytes | bytearray,
    *,
    min_tokens: int = DEFAULT_THINK_CLOSE_MIN_TOKENS,
) -> int:
    """Reference CPU step of the 31-bit XTML + UTF-8 + Think-Close FSM."""
    st = int(state)
    t = int(tok)
    prev_sec = st & 7
    prev_tph = (st >> 3) & 15
    prev_rem = (st >> 7) & 3
    prev_tlen = (st >> 9) & 511
    prev_tclean = (st >> 18) & 1
    prev_tline = (st >> 19) & 1
    prev_tlist = (st >> 20) & 1

    is_eom = t == TOK_END_OF_MSG
    is_open = t == TOK_OPEN
    is_close = t == TOK_CLOSE
    is_sep = t == TOK_SEP
    in_prompt_or_env = prev_sec in (SEC_PROMPT, SEC_ENVELOPE)
    in_think = prev_sec == SEC_THINK

    if is_eom:
        next_sec = SEC_PROMPT
        next_tph = TPH_NONE
    elif is_sep:
        next_sec = prev_sec
        if prev_tph == TPH_OPEN_THINK and in_prompt_or_env:
            next_sec = SEC_THINK
        elif prev_tph == TPH_OPEN_RESPONSE and in_prompt_or_env:
            next_sec = SEC_RESPONSE
        elif prev_tph == TPH_OPEN_TOOLS and in_prompt_or_env:
            next_sec = SEC_TOOLS
        elif prev_tph == TPH_CLOSE_THINK and in_think:
            next_sec = SEC_ENVELOPE
        elif prev_tph == TPH_CLOSE_RESPONSE and prev_sec == SEC_RESPONSE:
            next_sec = SEC_ENVELOPE
        elif prev_tph == TPH_CLOSE_TOOLS and prev_sec == SEC_TOOLS:
            next_sec = SEC_ENVELOPE
        next_tph = TPH_NONE
    elif is_open:
        next_sec = prev_sec
        next_tph = TPH_NONE if in_think else TPH_OPEN_START
    elif is_close:
        next_sec = prev_sec
        next_tph = TPH_CLOSE_START
    else:
        next_sec = prev_sec
        if prev_tph == TPH_OPEN_START:
            if t == TOK_THINK:
                next_tph = TPH_OPEN_THINK
            elif t == TOK_RESPONSE:
                next_tph = TPH_OPEN_RESPONSE
            elif t == TOK_TOOLS:
                next_tph = TPH_OPEN_TOOLS
            else:
                next_tph = TPH_OPEN_OTHER
        elif prev_tph in (TPH_OPEN_THINK, TPH_OPEN_RESPONSE, TPH_OPEN_TOOLS, TPH_OPEN_OTHER):
            next_tph = TPH_OPEN_OTHER
        elif prev_tph == TPH_CLOSE_START:
            if t == TOK_THINK:
                next_tph = TPH_CLOSE_THINK
            elif t == TOK_RESPONSE:
                next_tph = TPH_CLOSE_RESPONSE
            elif t == TOK_TOOLS:
                next_tph = TPH_CLOSE_TOOLS
            else:
                next_tph = TPH_CLOSE_OTHER
        elif prev_tph in (TPH_CLOSE_THINK, TPH_CLOSE_RESPONSE, TPH_CLOSE_TOOLS, TPH_CLOSE_OTHER):
            next_tph = TPH_CLOSE_OTHER
        else:
            next_tph = TPH_NONE

    vocab_size = len(lut)
    entry = int(lut[t]) if 0 <= t < vocab_size else 0
    mode = (entry >> 4) & 7
    next_rem = mode if mode < 4 else max(prev_rem - (mode - 3), 0)

    entered_think = (prev_sec != SEC_THINK) and (next_sec == SEC_THINK)
    stayed_think = (prev_sec == SEC_THINK) and (next_sec == SEC_THINK)
    is_body_tok = stayed_think and (prev_tph == TPH_NONE) and (next_tph == TPH_NONE) and (0 <= t < min(BASE_VOCAB_LIMIT, vocab_size))

    next_tlen = min(prev_tlen + 1, 511) if stayed_think else 0
    next_tclean = 1 if entered_think else 0
    next_tline = 1 if entered_think else 0
    next_tlist = 0

    if is_body_tok:
        ck = entry & 3
        lk = (entry >> 2) & 3
        if ck == TC_CLEAN_ALWAYS:
            next_tclean = 1
        elif ck == TC_CLEAN_DOT:
            next_tclean = 0 if prev_tlist else 1
        elif ck == TC_KEEP_CLEAN:
            next_tclean = prev_tclean
        else:
            next_tclean = 0

        if lk == TC_LINE_START:
            next_tline = 1
        elif lk == TC_LINE_KEEP_INDENT:
            next_tline = prev_tline
        else:
            next_tline = 0

        next_tlist = prev_tline if lk == TC_LINE_LIST_NUM else 0

    tc_guard = (
        next_sec == SEC_THINK
        and next_tph == TPH_NONE
        and (
            (next_tlen >= int(min_tokens) and next_tclean == 0)
            or (next_tlen >= 1 and next_rem != 0)
        )
    )
    return (
        (next_sec & 7)
        | ((next_tph & 15) << 3)
        | ((next_rem & 3) << 7)
        | ((next_tlen & 511) << 9)
        | ((next_tclean & 1) << 18)
        | ((next_tline & 1) << 19)
        | ((next_tlist & 1) << 20)
        | ((1 if tc_guard else 0) << 30)
    )


def think_close_fsm_scan_py(
    state: int,
    tokens,
    lut: list[int] | bytes | bytearray,
    *,
    min_tokens: int = DEFAULT_THINK_CLOSE_MIN_TOKENS,
) -> int:
    """Reference CPU scan of the Think-Close FSM across an iterable of token IDs."""
    st = int(state)
    for tok in tokens:
        st = think_close_fsm_step_py(st, int(tok), lut, min_tokens=min_tokens)
    return st


@triton.jit
def think_close_fsm_step_triton(
    state,
    tok,
    LutPtr,
    VOCAB_SIZE: tl.constexpr,
    THINK_MIN_TOKENS: tl.constexpr,
):
    """Advance the 31-bit XTML + UTF-8 + Think-Close FSM by one token."""
    st = state.to(tl.int32)
    t = tok.to(tl.int64)
    z = tl.full((), 0, tl.int32)
    one = tl.full((), 1, tl.int32)

    prev_sec = st & 7
    prev_tph = (st >> 3) & 15
    prev_rem = (st >> 7) & 3
    prev_tlen = (st >> 9) & 511
    prev_tclean = (st >> 18) & 1
    prev_tline = (st >> 19) & 1
    prev_tlist = (st >> 20) & 1

    is_eom = t == 163586
    is_open = t == 163587
    is_close = t == 163588
    is_sep = t == 163589
    in_prompt_or_env = (prev_sec == 0) | (prev_sec == 2)
    in_think = prev_sec == 1

    sep_sec = prev_sec
    sep_sec = tl.where((prev_tph == 2) & in_prompt_or_env, tl.full((), 1, tl.int32), sep_sec)
    sep_sec = tl.where((prev_tph == 3) & in_prompt_or_env, tl.full((), 3, tl.int32), sep_sec)
    sep_sec = tl.where((prev_tph == 4) & in_prompt_or_env, tl.full((), 4, tl.int32), sep_sec)
    sep_sec = tl.where((prev_tph == 7) & in_think, tl.full((), 2, tl.int32), sep_sec)
    sep_sec = tl.where((prev_tph == 8) & (prev_sec == 3), tl.full((), 2, tl.int32), sep_sec)
    sep_sec = tl.where((prev_tph == 9) & (prev_sec == 4), tl.full((), 2, tl.int32), sep_sec)

    next_sec = tl.where(is_eom, z, tl.where(is_sep, sep_sec, prev_sec))

    open_name_tph = tl.where(
        t == 39964, tl.full((), 2, tl.int32),
        tl.where(
            t == 12092, tl.full((), 3, tl.int32),
            tl.where(t == 25385, tl.full((), 4, tl.int32), tl.full((), 5, tl.int32)),
        ),
    )
    close_name_tph = tl.where(
        t == 39964, tl.full((), 7, tl.int32),
        tl.where(
            t == 12092, tl.full((), 8, tl.int32),
            tl.where(t == 25385, tl.full((), 9, tl.int32), tl.full((), 10, tl.int32)),
        ),
    )
    ns_tph = z
    ns_tph = tl.where(prev_tph == 1, open_name_tph, ns_tph)
    ns_tph = tl.where((prev_tph >= 2) & (prev_tph <= 5), tl.full((), 5, tl.int32), ns_tph)
    ns_tph = tl.where(prev_tph == 6, close_name_tph, ns_tph)
    ns_tph = tl.where((prev_tph >= 7) & (prev_tph <= 10), tl.full((), 10, tl.int32), ns_tph)

    next_tph = tl.where(
        is_eom | is_sep,
        z,
        tl.where(
            is_open,
            tl.where(in_think, z, one),
            tl.where(is_close, tl.full((), 6, tl.int32), ns_tph),
        ),
    )

    in_vocab = (t >= 0) & (t < VOCAB_SIZE)
    t_safe = tl.minimum(tl.maximum(t, tl.full((), 0, tl.int64)), tl.full((), VOCAB_SIZE - 1, tl.int64))
    entry = tl.where(in_vocab, tl.load(LutPtr + t_safe).to(tl.int32), z)
    mode = (entry >> 4) & 7
    next_rem = tl.where(mode < 4, mode, tl.maximum(prev_rem - (mode - 3), z))

    entered_think = (prev_sec != 1) & (next_sec == 1)
    stayed_think = (prev_sec == 1) & (next_sec == 1)
    is_body_tok = stayed_think & (prev_tph == 0) & (next_tph == 0) & (t >= 0) & (t < 163584) & in_vocab

    next_tlen = tl.where(stayed_think, tl.minimum(prev_tlen + one, tl.full((), 511, tl.int32)), z)
    ck = entry & 3
    lk = (entry >> 2) & 3
    body_tclean = tl.where(
        ck == 1, one,
        tl.where(
            ck == 2, tl.where(prev_tlist != 0, z, one),
            tl.where(ck == 3, prev_tclean, z),
        ),
    )
    body_tline = tl.where(
        lk == 1, one,
        tl.where(lk == 2, prev_tline, z),
    )
    body_tlist = tl.where(lk == 3, prev_tline, z)
    next_tclean = tl.where(is_body_tok, body_tclean, tl.where(entered_think, one, z))
    next_tline = tl.where(is_body_tok, body_tline, tl.where(entered_think, one, z))
    next_tlist = tl.where(is_body_tok, body_tlist, z)

    tc_guard = (
        (next_sec == 1)
        & (next_tph == 0)
        & (((next_tlen >= THINK_MIN_TOKENS) & (next_tclean == 0)) | ((next_tlen >= 1) & (next_rem != 0)))
    )
    tc_guard_bit = tl.where(tc_guard, one, z)
    return (
        (next_sec & 7)
        | ((next_tph & 15) << 3)
        | ((next_rem & 3) << 7)
        | ((next_tlen & 511) << 9)
        | ((next_tclean & 1) << 18)
        | ((next_tline & 1) << 19)
        | ((next_tlist & 1) << 20)
        | (tc_guard_bit << 30)
    )


@triton.jit
def _think_close_fsm_advance_kernel(
    TokenIdsPtr,
    QueryStartPtr,
    LengthsPtr,
    StateRowsPtr,
    PoolStatePtr,
    MemoryCapacityPtr,
    LutPtr,
    state_row_stride,
    ROWS: tl.constexpr,
    TOKENS: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    THINK_MIN_TOKENS: tl.constexpr,
):
    """Advance continuation-row Think-Close FSM for every active prefill or decode row."""
    row = tl.program_id(0).to(tl.int64)
    if row >= ROWS:
        return
    length = tl.load(LengthsPtr + row).to(tl.int32)
    state_row = tl.load(StateRowsPtr + row).to(tl.int64)
    mem_cap = tl.load(MemoryCapacityPtr).to(tl.int64)
    if (length <= 0) | (state_row <= 0) | (state_row >= mem_cap):
        return
    qstart = tl.load(QueryStartPtr + row).to(tl.int32)
    if (qstart < 0) | (qstart >= TOKENS):
        return
    st_ptr = PoolStatePtr + state_row * state_row_stride
    st = tl.load(st_ptr).to(tl.int32)
    limit = tl.minimum(length, TOKENS - qstart)
    for i in range(limit):
        tok = tl.load(TokenIdsPtr + qstart + i).to(tl.int64)
        st = think_close_fsm_step_triton(st, tok, LutPtr, VOCAB_SIZE, THINK_MIN_TOKENS)
    tl.store(st_ptr, st)


@triton.jit
def _think_close_guard_slots_kernel(
    LogitsPtr,
    PoolStatePtr,
    MemoryCapacityPtr,
    StateRowsPtr,
    RowSlotIdsPtr,
    RowGenerationsPtr,
    LiveRowsPtr,
    ReqGenerationPtr,
    ReqStatusPtr,
    ReqGeneratedPtr,
    ReqMaxNewPtr,
    SampleEnabledPtr,
    logits_row_stride,
    pool_state_stride,
    req_state_stride,
    vocab_offset,
    VOCAB_SLICE: tl.constexpr,
    CAPACITY: tl.constexpr,
    CLOSE_TOKEN_ID: tl.constexpr,
    RUNNING: tl.constexpr,
    HAS_SAMPLE_ENABLED: tl.constexpr,
    INDEX_STATE_BY_SLOT: tl.constexpr,
    THINK_CLOSE_PENALTY: tl.constexpr,
):
    """Apply single-element FP32 penalty to ``<|close|>`` on guarded generation or resume rows."""
    row = tl.program_id(0).to(tl.int64)
    live = tl.load(LiveRowsPtr).to(tl.int32)
    slot = tl.load(RowSlotIdsPtr + row).to(tl.int32)
    active = (row < live) & (slot >= 0) & (slot < CAPACITY)
    safe_slot = tl.minimum(tl.maximum(slot, tl.full((), 0, tl.int32)), tl.full((), CAPACITY - 1, tl.int32))
    if HAS_SAMPLE_ENABLED:
        active = active & (tl.load(SampleEnabledPtr + row).to(tl.int32) != 0)
    active = active & (tl.load(ReqGenerationPtr + safe_slot) == tl.load(RowGenerationsPtr + row))
    active = active & (tl.load(ReqStatusPtr + safe_slot).to(tl.int32) == RUNNING)
    active = active & (tl.load(ReqGeneratedPtr + safe_slot) < tl.load(ReqMaxNewPtr + safe_slot))
    if not active:
        return
    if INDEX_STATE_BY_SLOT:
        state_row = tl.load(StateRowsPtr + safe_slot.to(tl.int64) * req_state_stride).to(tl.int64)
    else:
        state_row = tl.load(StateRowsPtr + row).to(tl.int64)
    mem_cap = tl.load(MemoryCapacityPtr).to(tl.int64)
    if (state_row <= 0) | (state_row >= mem_cap):
        return
    st = tl.load(PoolStatePtr + state_row * pool_state_stride).to(tl.int32)
    if (((st >> 30) & 1) != 0) & (CLOSE_TOKEN_ID >= vocab_offset) & (CLOSE_TOKEN_ID < vocab_offset + VOCAB_SLICE):
        tc_ptr = LogitsPtr + row * logits_row_stride + (CLOSE_TOKEN_ID - vocab_offset)
        tc_val = tl.load(tc_ptr).to(tl.float32)
        tl.store(tc_ptr, (tc_val + THINK_CLOSE_PENALTY).to(LogitsPtr.dtype.element_ty))


@triton.jit
def _think_close_guard_verify_kernel(
    LogitsPtr,
    PoolStatePtr,
    MemoryCapacityPtr,
    LutPtr,
    StateRowsPtr,
    CandidatesPtr,
    LengthsPtr,
    LiveRowsPtr,
    SampleIndicesPtr,
    logits_row_stride,
    pool_state_stride,
    cand_row_stride,
    vocab_offset,
    LOGITS_ROWS: tl.constexpr,
    VOCAB_SLICE: tl.constexpr,
    BATCH: tl.constexpr,
    WIDTH: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    CLOSE_TOKEN_ID: tl.constexpr,
    THINK_MIN_TOKENS: tl.constexpr,
    THINK_CLOSE_PENALTY: tl.constexpr,
    USE_SAMPLE_INDICES: tl.constexpr,
):
    """Step each verify request's FSM in registers and penalize guarded ``<|close|>`` logits in place."""
    row = tl.program_id(0).to(tl.int64)
    live = tl.load(LiveRowsPtr).to(tl.int32)
    if (row >= live) | (row >= BATCH):
        return
    length = tl.load(LengthsPtr + row).to(tl.int32)
    state_row = tl.load(StateRowsPtr + row).to(tl.int64)
    mem_cap = tl.load(MemoryCapacityPtr).to(tl.int64)
    if (length <= 0) | (state_row <= 0) | (state_row >= mem_cap):
        return
    in_shard = (CLOSE_TOKEN_ID >= vocab_offset) & (CLOSE_TOKEN_ID < vocab_offset + VOCAB_SLICE)
    if not in_shard:
        return
    st = tl.load(PoolStatePtr + state_row * pool_state_stride).to(tl.int32)
    col_offset = CLOSE_TOKEN_ID - vocab_offset
    for col in tl.static_range(WIDTH):
        if col < length:
            tok = tl.load(CandidatesPtr + row * cand_row_stride + col).to(tl.int64)
            st = think_close_fsm_step_triton(st, tok, LutPtr, VOCAB_SIZE, THINK_MIN_TOKENS)
            if ((st >> 30) & 1) != 0:
                if USE_SAMPLE_INDICES:
                    head_row = tl.load(SampleIndicesPtr + row * WIDTH + col).to(tl.int64)
                else:
                    head_row = row * WIDTH + col
                if (head_row >= 0) & (head_row < LOGITS_ROWS):
                    tc_ptr = LogitsPtr + head_row * logits_row_stride + col_offset
                    tc_val = tl.load(tc_ptr).to(tl.float32)
                    tl.store(tc_ptr, (tc_val + THINK_CLOSE_PENALTY).to(LogitsPtr.dtype.element_ty))


@triton.jit
def _think_close_fsm_commit_speculative_kernel(
    PoolStatePtr,
    MemoryCapacityPtr,
    LutPtr,
    StateRowsPtr,
    CandidatesPtr,
    EmittedCountPtr,
    pool_state_stride,
    cand_row_stride,
    BATCH: tl.constexpr,
    WIDTH: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    THINK_MIN_TOKENS: tl.constexpr,
):
    """Persist committed speculative tokens into each active row's continuation Think-Close state."""
    row = tl.program_id(0).to(tl.int64)
    if row >= BATCH:
        return
    emitted = tl.load(EmittedCountPtr + row).to(tl.int32)
    state_row = tl.load(StateRowsPtr + row).to(tl.int64)
    mem_cap = tl.load(MemoryCapacityPtr).to(tl.int64)
    if (emitted <= 0) | (state_row <= 0) | (state_row >= mem_cap):
        return
    st_ptr = PoolStatePtr + state_row * pool_state_stride
    st = tl.load(st_ptr).to(tl.int32)
    limit = tl.minimum(emitted, WIDTH)
    for col in tl.static_range(WIDTH):
        if col < limit:
            tok = tl.load(CandidatesPtr + row * cand_row_stride + col).to(tl.int64)
            st = think_close_fsm_step_triton(st, tok, LutPtr, VOCAB_SIZE, THINK_MIN_TOKENS)
    tl.store(st_ptr, st)


def _check_pool_state(pool_state: torch.Tensor, memory_capacity: torch.Tensor) -> None:
    if pool_state.ndim != 2 or pool_state.shape[1] != 1 or pool_state.dtype != torch.int32:
        raise ValueError(
            f"pool_state must be int32 [rows, 1], got {pool_state.dtype} {tuple(pool_state.shape)}"
        )
    if memory_capacity.ndim < 1 or memory_capacity.numel() < 1 or memory_capacity.dtype != torch.int64:
        raise ValueError("memory_capacity must be a nonempty int64 tensor")


def advance_think_close(
    token_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    lengths: torch.Tensor,
    state_rows: torch.Tensor,
    pool_state: torch.Tensor,
    memory_capacity: torch.Tensor,
    guard: ThinkCloseGuardWeights,
    *,
    rows: int,
    tokens: int,
) -> None:
    """Advance ``think_close_state`` for every active prefill or decode row."""
    _check_pool_state(pool_state, memory_capacity)
    if rows <= 0 or tokens <= 0:
        return
    if not pool_state.is_cuda:
        mem_cap = int(memory_capacity.reshape(-1)[0].item())
        lut_bytes = guard.lut_bytes
        for r in range(int(rows)):
            length = int(lengths[r].item())
            sr = int(state_rows[r].item())
            if length <= 0 or sr <= 0 or sr >= mem_cap:
                continue
            qstart = int(query_start_loc[r].item())
            if qstart < 0 or qstart >= int(tokens):
                continue
            limit = min(length, int(tokens) - qstart)
            st = int(pool_state[sr, 0].item())
            toks = token_ids[qstart : qstart + limit].detach().cpu().tolist()
            pool_state[sr, 0] = think_close_fsm_scan_py(st, toks, lut_bytes, min_tokens=guard.min_tokens)
        return
    torch.library.wrap_triton(_think_close_fsm_advance_kernel)[(int(rows),)](
        token_ids,
        query_start_loc,
        lengths,
        state_rows,
        pool_state,
        memory_capacity,
        guard.lut,
        pool_state.stride(0),
        ROWS=int(rows),
        TOKENS=int(tokens),
        VOCAB_SIZE=int(guard.lut.numel()),
        THINK_MIN_TOKENS=int(guard.min_tokens),
        num_warps=1,
        enable_fp_fusion=False,
    )


def apply_think_close_guard_slots(
    logits: torch.Tensor,
    pool_state: torch.Tensor,
    memory_capacity: torch.Tensor,
    guard: ThinkCloseGuardWeights,
    requests,
    state_rows: torch.Tensor,
    row_slot_ids: torch.Tensor,
    row_generations: torch.Tensor,
    live_rows: torch.Tensor,
    *,
    sample_enabled: torch.Tensor | None = None,
    index_state_by_slot: bool = False,
    vocab_offset: int = 0,
) -> torch.Tensor:
    """Apply the Think-Close Guard logit penalty in place for generation or resume rows."""
    _check_pool_state(pool_state, memory_capacity)
    if logits.ndim != 2 or logits.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"think-close guard requires 2D BF16 or FP32 logits, got {logits.dtype} {tuple(logits.shape)}")
    rows, vocab_slice = logits.shape
    close_id = int(guard.close_token_id)
    if rows == 0 or vocab_slice == 0 or not (vocab_offset <= close_id < vocab_offset + vocab_slice):
        return logits
    if not logits.is_cuda:
        cap = int(requests.capacity)
        live = int(live_rows.reshape(-1)[0].item())
        mem_cap = int(memory_capacity.reshape(-1)[0].item())
        tc_col = close_id - int(vocab_offset)
        for r in range(rows):
            if r >= live:
                continue
            slot = int(row_slot_ids[r].item())
            if slot < 0 or slot >= cap:
                continue
            if sample_enabled is not None and int(sample_enabled[r].item()) == 0:
                continue
            if int(requests.generation[slot].item()) != int(row_generations[r].item()):
                continue
            if int(requests.status[slot].item()) != RUNNING_STATE:
                continue
            if int(requests.generated_tokens[slot].item()) >= int(requests.max_new_tokens[slot].item()):
                continue
            sr = int(state_rows[slot, 0].item()) if index_state_by_slot else int(state_rows[r].item())
            if sr <= 0 or sr >= mem_cap:
                continue
            st = int(pool_state[sr, 0].item())
            if (st >> 30) & 1:
                logits[r, tc_col] = (logits[r, tc_col].float() + float(guard.penalty)).to(logits.dtype)
        return logits
    if logits.stride(-1) != 1:
        raise ValueError("CUDA think-close guard requires contiguous inner logit dimension")
    has_se = sample_enabled is not None
    se_buf = sample_enabled if has_se else row_slot_ids
    req_state_stride = state_rows.stride(0) if index_state_by_slot else 1
    torch.library.wrap_triton(_think_close_guard_slots_kernel)[(rows,)](
        logits,
        pool_state,
        memory_capacity,
        state_rows,
        row_slot_ids,
        row_generations,
        live_rows,
        requests.generation,
        requests.status,
        requests.generated_tokens,
        requests.max_new_tokens,
        se_buf,
        logits.stride(0),
        pool_state.stride(0),
        req_state_stride,
        int(vocab_offset),
        VOCAB_SLICE=vocab_slice,
        CAPACITY=int(requests.capacity),
        CLOSE_TOKEN_ID=close_id,
        RUNNING=RUNNING_STATE,
        HAS_SAMPLE_ENABLED=has_se,
        INDEX_STATE_BY_SLOT=bool(index_state_by_slot),
        THINK_CLOSE_PENALTY=float(guard.penalty),
        num_warps=1,
        enable_fp_fusion=False,
    )
    return logits


def apply_think_close_guard_verify(
    logits: torch.Tensor,
    pool_state: torch.Tensor,
    memory_capacity: torch.Tensor,
    guard: ThinkCloseGuardWeights,
    state_rows: torch.Tensor,
    candidates: torch.Tensor,
    lengths: torch.Tensor,
    live_rows: torch.Tensor,
    *,
    width: int,
    sample_indices: torch.Tensor | None = None,
    vocab_offset: int = 0,
) -> torch.Tensor:
    """Apply the Think-Close Guard logit penalty in place across speculative verification rows."""
    _check_pool_state(pool_state, memory_capacity)
    if logits.ndim not in (2, 3) or logits.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(
            f"verify think-close guard requires 2D or 3D BF16/FP32 logits, got {logits.dtype} {tuple(logits.shape)}"
        )
    if not logits.is_contiguous():
        raise ValueError("verify think-close guard requires contiguous logits")
    logits_2d = logits.view(-1, logits.shape[-1])
    logits_rows, vocab_slice = logits_2d.shape
    batch = int(lengths.numel())
    close_id = int(guard.close_token_id)
    if (
        batch <= 0
        or width <= 0
        or logits_rows == 0
        or vocab_slice == 0
        or not (vocab_offset <= close_id < vocab_offset + vocab_slice)
    ):
        return logits
    if not logits_2d.is_cuda:
        live = int(live_rows.reshape(-1)[0].item())
        mem_cap = int(memory_capacity.reshape(-1)[0].item())
        lut_bytes = guard.lut_bytes
        tc_col = close_id - int(vocab_offset)
        for r in range(min(batch, live)):
            length = min(int(lengths[r].item()), int(width))
            sr = int(state_rows[r].item())
            if length <= 0 or sr <= 0 or sr >= mem_cap:
                continue
            st = int(pool_state[sr, 0].item())
            for c in range(length):
                tok = int(candidates[r, c].item())
                st = think_close_fsm_step_py(st, tok, lut_bytes, min_tokens=guard.min_tokens)
                if (st >> 30) & 1:
                    head_row = int(sample_indices[r * width + c].item()) if sample_indices is not None else r * width + c
                    if 0 <= head_row < logits_rows:
                        logits_2d[head_row, tc_col] = (
                            logits_2d[head_row, tc_col].float() + float(guard.penalty)
                        ).to(logits_2d.dtype)
        return logits
    use_si = sample_indices is not None
    si_buf = sample_indices if use_si else state_rows
    torch.library.wrap_triton(_think_close_guard_verify_kernel)[(batch,)](
        logits_2d,
        pool_state,
        memory_capacity,
        guard.lut,
        state_rows,
        candidates,
        lengths,
        live_rows,
        si_buf,
        logits_2d.stride(0),
        pool_state.stride(0),
        candidates.stride(0),
        int(vocab_offset),
        LOGITS_ROWS=logits_rows,
        VOCAB_SLICE=vocab_slice,
        BATCH=batch,
        WIDTH=int(width),
        VOCAB_SIZE=int(guard.lut.numel()),
        CLOSE_TOKEN_ID=close_id,
        THINK_MIN_TOKENS=int(guard.min_tokens),
        THINK_CLOSE_PENALTY=float(guard.penalty),
        USE_SAMPLE_INDICES=use_si,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return logits


def commit_think_close_speculative(
    pool_state: torch.Tensor,
    memory_capacity: torch.Tensor,
    guard: ThinkCloseGuardWeights,
    state_rows: torch.Tensor,
    candidates: torch.Tensor,
    emitted_count: torch.Tensor,
    *,
    width: int,
) -> None:
    """Commit accepted speculative tokens into each active row's continuation Think-Close state."""
    _check_pool_state(pool_state, memory_capacity)
    batch = int(emitted_count.numel())
    if batch <= 0 or width <= 0:
        return
    if not pool_state.is_cuda:
        mem_cap = int(memory_capacity.reshape(-1)[0].item())
        lut_bytes = guard.lut_bytes
        for r in range(batch):
            cnt = min(int(emitted_count[r].item()), int(width))
            sr = int(state_rows[r].item())
            if cnt <= 0 or sr <= 0 or sr >= mem_cap:
                continue
            st = int(pool_state[sr, 0].item())
            toks = [int(candidates[r, c].item()) for c in range(cnt)]
            pool_state[sr, 0] = think_close_fsm_scan_py(st, toks, lut_bytes, min_tokens=guard.min_tokens)
        return
    torch.library.wrap_triton(_think_close_fsm_commit_speculative_kernel)[(batch,)](
        pool_state,
        memory_capacity,
        guard.lut,
        state_rows,
        candidates,
        emitted_count,
        pool_state.stride(0),
        candidates.stride(0),
        BATCH=batch,
        WIDTH=int(width),
        VOCAB_SIZE=int(guard.lut.numel()),
        THINK_MIN_TOKENS=int(guard.min_tokens),
        num_warps=1,
        enable_fp_fusion=False,
    )


class KimiThinkCloseCompletionHook:
    """Kimi-local completion hook connecting ThinkCloseGuardWeights to shared serving blocks.

    Caches the continuation pool's reserved ``think_close_state`` region once at
    construction so dynamic runtime STATE_ROWS growth never indexes past the
    initial backing allocation.
    """

    def __init__(
        self,
        guard: ThinkCloseGuardWeights,
        pool,
        *,
        vocab_offset: int = 0,
    ) -> None:
        self._guard = guard
        self._pool_state = getattr(pool, "reserved_region", pool.region)(THINK_CLOSE_STATE_REGION)
        self._memory_capacity = pool.memory_capacity
        self._vocab_offset = int(vocab_offset)

    def bind_parallel_draft(self, round_obj) -> KimiThinkCloseCompletionHook:
        """Bind per-rank vocabulary slice offset for a PreparedParallelDraftRound."""
        if round_obj.vocabulary_parallel or round_obj.sparse_verification:
            local_vocab_slice = int(round_obj.decoder.local_logits.shape[-1])
            vocab_offset = int(round_obj.owner.weights.shard.rank * local_vocab_slice)
        else:
            vocab_offset = 0
        bound = KimiThinkCloseCompletionHook.__new__(KimiThinkCloseCompletionHook)
        bound._guard = self._guard
        bound._pool_state = self._pool_state
        bound._memory_capacity = self._memory_capacity
        bound._vocab_offset = vocab_offset
        return bound

    def on_generation(self, metadata, logits: torch.Tensor | None, *, batch, sample: bool) -> None:
        advance_think_close(
            metadata.token_ids,
            metadata.query_start_loc,
            metadata.lengths,
            metadata.state_rows,
            self._pool_state,
            self._memory_capacity,
            self._guard,
            rows=batch.rows,
            tokens=batch.tokens,
        )
        if sample and logits is not None:
            b = batch.inputs
            rows = batch.rows
            apply_think_close_guard_slots(
                logits,
                self._pool_state,
                self._memory_capacity,
                self._guard,
                batch.requests,
                metadata.state_rows,
                b.row_slot_ids[:rows],
                b.row_generations[:rows],
                b.live_rows,
                sample_enabled=b.sample_enabled[:rows],
                index_state_by_slot=False,
                vocab_offset=self._vocab_offset,
            )

    def on_resume(self, logits: torch.Tensor, *, requests, inputs, rows: int) -> None:
        # Resume samples from a restored hidden state without consuming a token;
        # think_close_state already reflects all consumed prefix tokens.
        apply_think_close_guard_slots(
            logits,
            self._pool_state,
            self._memory_capacity,
            self._guard,
            requests,
            inputs.request_state_rows,
            inputs.row_slot_ids[:rows],
            inputs.row_generations[:rows],
            inputs.live_rows,
            sample_enabled=None,
            index_state_by_slot=True,
            vocab_offset=self._vocab_offset,
        )

    def on_verify_logits(
        self,
        logits: torch.Tensor,
        *,
        metadata,
        proposal,
        inputs,
        width: int,
        compact: bool,
    ) -> None:
        apply_think_close_guard_verify(
            logits,
            self._pool_state,
            self._memory_capacity,
            self._guard,
            metadata.state_rows,
            proposal.candidates,
            metadata.lengths,
            inputs.live_rows,
            width=width,
            sample_indices=metadata.sample_indices if compact else None,
            vocab_offset=self._vocab_offset,
        )

    def on_speculative_commit(self, *, metadata, proposal, emitted_count: torch.Tensor, width: int) -> None:
        commit_think_close_speculative(
            self._pool_state,
            self._memory_capacity,
            self._guard,
            metadata.state_rows,
            proposal.candidates,
            emitted_count,
            width=width,
        )
