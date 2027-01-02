# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Multilingual byte-level BPE split-prefix shadow guard for full-vocabulary logits.

In byte-level BPE vocabularies (both ``tiktoken.model`` and HuggingFace ``tokenizer.json``),
cross-character byte merges can introduce incomplete-tail bridge tokens that begin with a
UTF-8 continuation byte (``0x80..0xBF``), cross into the next character of the same script,
and terminate mid-UTF-8 character. When the tokenizer encodes a complete single-character
multi-byte letter token ``M`` followed by a compatible character, BPE can split ``M`` into
its 1-byte-shorter incomplete-UTF-8 prefix ``P = raw(M)[:-1]`` followed by that bridge token.
Under long-context logit compression at ``temperature=1.0`` and ``0 < top_p < 1``, ``P`` can
retain enough tail mass to enter the sampling nucleus while ``M`` is already the unique global
argmax, causing stochastic sampling to emit an unintended incomplete-UTF-8 prefix that
continues into a corrupted character.

This component derives all same-script incomplete-tail cross-character bridge pairs
``(M, P)`` deterministically from the checkpoint tokenizer at preparation time (zero
hardcoded token IDs, zero continuation-pool state, zero Helios runtime changes) and applies
a three-pass exact FP32 logit guard before full-vocabulary sampling or speculative target
verification using invocation-local temporary buffers:

1. Pass 1a (``(rows,)``) runs a single CTA per row to check active, unconstrained, neutral
   nucleus decoding (``temperature == 1.0, 0 < top_p < 1, min_p == 0, no top_k/penalties``)
   and perform a fast L1 pre-scan over the ``<= 512`` paired logits. Non-matching rows record
   ``p_tid = -1`` and do no further work.
2. Pass 1b (``(rows, 32)``) checks ``p_tid < 0`` first and returns immediately on a single
   scalar load for non-matching rows. Only on rows passing the pre-scan does it scan the full
   vocabulary across 32 splits in FP32 to verify finiteness, confirm ``M`` is the strict
   unique global argmax, accumulate tail mass ``R = sum_{t != M, P} exp(val(t) - val(M))``,
   and compute strict lower bounds on probability mass strictly above ``P`` before and after
   applying ``penalty`` (rounded through the storage dtype).
3. Pass 2 (``(rows,)``) reduces the 32 splits and writes a single scalar
   ``logits[row, P] = cast(lp + penalty)`` only when all conditions hold using the request's
   own ``top_p``: ``M`` is unique finite argmax, ``R <= max_tail_r``,
   ``H_lo < (top_p + 1e-4) * Z_pre`` (closing boundary deadzones and probability ties), and
   ``Hp_lo > (top_p + 1e-4) * Z_post`` (certifying strict post-penalty nucleus eviction).
   Every other token and every non-qualifying row remain bit-exact untouched.
"""

from __future__ import annotations

import base64
import codecs
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import struct
import unicodedata

from ignition.components.sampling import RUNNING

from hyperflare_recipes.components._cuda_device import cuda_device_context, same_operand_device
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor
import torch
import triton
import triton.language as tl

DEFAULT_SHADOW_PENALTY = -8.0
DEFAULT_SHADOW_GAP_MIN = 1.25
DEFAULT_SHADOW_MAX_TAIL_R = 0.25

MAX_ABS_SHADOW_PENALTY = 100.0
MAX_SHADOW_GAP_MIN = 50.0
MAX_SHADOW_TAIL_R = 0.99
MAX_SHADOW_PAIRS = 512
SHADOW_MIN_PAD = 16
SHADOW_NUM_SPLITS = 32
SHADOW_SCAN_BLOCK_V = 1024

SHADOW_ALGO_VERSION = "exact-3pass-prescan-fp32-dynamic-top-p-tie-safe"
SHADOW_BOUND_EPS = 1e-4
SHADOW_TIE_REL_EPS = 1e-5


def _gpt2_unicode_to_byte() -> dict[str, int]:
    """Return the inverse GPT-2 byte-level BPE unicode mapping used by HuggingFace tokenizer.json."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    extra = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + extra)
            extra += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def _unicode_script_tag(ch: str) -> str:
    """Return the coarse Unicode script family tag for a letter character."""
    name = unicodedata.name(ch, "")
    return name.split(" ", 1)[0] if name else ""


def _is_incomplete_cross_bridge(raw: bytes) -> bool:
    """Return True iff ``raw`` begins with one UTF-8 continuation byte, crosses a character boundary, and ends mid-UTF-8."""
    if len(raw) < 2 or not (0x80 <= raw[0] <= 0xBF):
        return False
    # Single-byte prefix splits P = raw(M)[:-1] leave exactly one trailing continuation byte
    # before the next character begins.
    if 0x80 <= raw[1] <= 0xBF:
        return False
    tail = raw[1:]
    try:
        _, consumed = codecs.utf_8_decode(tail, "strict", False)
    except UnicodeDecodeError:
        return False
    return consumed < len(tail)


@lru_cache(maxsize=None)
def _representative_letters_for_utf8_prefix(byte_prefix: bytes, *, limit: int = 6) -> tuple[str, ...]:
    """Return up to ``limit`` representative Unicode letters per script whose UTF-8 starts with ``byte_prefix``."""
    if not byte_prefix:
        return ()
    b0 = byte_prefix[0]
    if b0 < 0x80:
        ch = chr(b0)
        return (ch,) if unicodedata.category(ch).startswith("L") else ()
    if 0xC2 <= b0 <= 0xDF:
        lo = (b0 & 0x1F) << 6
        hi = lo | 0x3F
    elif 0xE0 <= b0 <= 0xEF:
        if len(byte_prefix) == 1:
            lo = (b0 & 0x0F) << 12
            hi = lo | 0xFFF
        elif 0x80 <= byte_prefix[1] <= 0xBF:
            lo = ((b0 & 0x0F) << 12) | ((byte_prefix[1] & 0x3F) << 6)
            hi = lo | 0x3F
        else:
            return ()
    elif 0xF0 <= b0 <= 0xF4:
        if len(byte_prefix) == 1:
            lo = (b0 & 0x07) << 18
            hi = lo | 0x3FFFF
        elif len(byte_prefix) == 2 and 0x80 <= byte_prefix[1] <= 0xBF:
            lo = ((b0 & 0x07) << 18) | ((byte_prefix[1] & 0x3F) << 12)
            hi = lo | 0xFFF
        elif len(byte_prefix) == 3 and 0x80 <= byte_prefix[1] <= 0xBF and 0x80 <= byte_prefix[2] <= 0xBF:
            lo = ((b0 & 0x07) << 18) | ((byte_prefix[1] & 0x3F) << 12) | ((byte_prefix[2] & 0x3F) << 6)
            hi = lo | 0x3F
        else:
            return ()
    else:
        return ()

    out: list[str] = []
    per_script: dict[str, int] = defaultdict(int)
    span = max(1, hi - lo)
    # Scan every code point for 2-byte and 3-byte prefixes (span <= 4095) so multi-script
    # lead bytes (e.g. 0xE0, 0xE1, 0xEA covering Yi + Hangul U+AC00..U+AFFF) never miss a script.
    step = 1 if span <= 4096 else max(1, span // 2048)
    for cp in range(max(lo, 0x80), min(hi + 1, 0x110000), step):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        ch = chr(cp)
        if unicodedata.category(ch).startswith("L") and ch.encode("utf-8").startswith(byte_prefix):
            tag = _unicode_script_tag(ch)
            if tag and per_script[tag] < limit:
                per_script[tag] += 1
                out.append(ch)
    return tuple(out)


def _bpe_encode_tiktoken_bytes(raw: bytes, byte_ranks: dict[bytes, int]) -> list[int]:
    """Exact rank-order byte-level BPE merge matching tiktoken mergeable_ranks."""
    parts = [bytes([b]) for b in raw]
    while len(parts) >= 2:
        best_rank: int | None = None
        best_idx = -1
        for i in range(len(parts) - 1):
            rank = byte_ranks.get(parts[i] + parts[i + 1])
            if rank is not None and (best_rank is None or rank < best_rank):
                best_rank = rank
                best_idx = i
        if best_idx < 0:
            break
        parts[best_idx : best_idx + 2] = [parts[best_idx] + parts[best_idx + 1]]
    return [byte_ranks[p] for p in parts if p in byte_ranks]


def _bpe_encode_hf_bytes(
    raw: bytes,
    pair_ranks: dict[tuple[bytes, bytes], int],
    id_by_bytes: dict[bytes, int],
) -> list[int]:
    """Exact pair-rank byte-level BPE merge matching HuggingFace ByteLevel BPE merges."""
    parts = [bytes([b]) for b in raw]
    while len(parts) >= 2:
        best_rank: int | None = None
        best_idx = -1
        for i in range(len(parts) - 1):
            rank = pair_ranks.get((parts[i], parts[i + 1]))
            if rank is not None and (best_rank is None or rank < best_rank):
                best_rank = rank
                best_idx = i
        if best_idx < 0:
            break
        parts[best_idx : best_idx + 2] = [parts[best_idx] + parts[best_idx + 1]]
    return [id_by_bytes[p] for p in parts if p in id_by_bytes]


def _load_tokenizer_bpe_spec(
    checkpoint_dir: Path,
    vocab_size: int,
) -> tuple[str, str, dict[int, bytes], dict[bytes, int] | None, dict[tuple[bytes, bytes], int] | None]:
    """Load byte-level BPE vocabulary and merge ranks from ``tiktoken.model`` or ``tokenizer.json``."""
    tik_path = checkpoint_dir / "tiktoken.model"
    hf_path = checkpoint_dir / "tokenizer.json"

    if tik_path.is_file():
        raw_bytes = tik_path.read_bytes()
        digest = hashlib.sha256(raw_bytes).hexdigest()
        vocab: dict[int, bytes] = {}
        for line in raw_bytes.decode("utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) != 2:
                continue
            tid = int(parts[1])
            if 0 <= tid < vocab_size:
                vocab[tid] = base64.b64decode(parts[0])
        byte_ranks = {raw: tid for tid, raw in vocab.items()}
        return "tiktoken", digest, vocab, byte_ranks, None

    if hf_path.is_file():
        raw_bytes = hf_path.read_bytes()
        digest = hashlib.sha256(raw_bytes).hexdigest()
        spec = json.loads(raw_bytes.decode("utf-8"))
        model = spec.get("model") or {}
        if model.get("type") not in (None, "BPE"):
            raise ValueError(f"BPE shadow guard requires a BPE tokenizer, got model.type={model.get('type')!r}")
        raw_vocab = model.get("vocab") or {}
        raw_merges = model.get("merges") or []
        u2b = _gpt2_unicode_to_byte()
        added_special = {
            int(tok["id"])
            for tok in (spec.get("added_tokens") or ())
            if tok.get("special") and "id" in tok
        }
        vocab = {}
        for tok_str, tid_val in raw_vocab.items():
            tid = int(tid_val)
            if tid in added_special or not (0 <= tid < vocab_size):
                continue
            if tok_str and all(ch in u2b for ch in tok_str):
                vocab[tid] = bytes(u2b[ch] for ch in tok_str)
        pair_ranks: dict[tuple[bytes, bytes], int] = {}
        for rank_idx, entry in enumerate(raw_merges):
            if isinstance(entry, list) and len(entry) == 2:
                a_str, b_str = entry[0], entry[1]
            elif isinstance(entry, str) and " " in entry:
                a_str, b_str = entry.split(" ", 1)
            else:
                continue
            if all(ch in u2b for ch in a_str) and all(ch in u2b for ch in b_str):
                key = (bytes(u2b[ch] for ch in a_str), bytes(u2b[ch] for ch in b_str))
                if key not in pair_ranks:
                    pair_ranks[key] = rank_idx
        return "tokenizer_json", digest, vocab, None, pair_ranks

    raise FileNotFoundError(
        f"BPE shadow guard requires tiktoken.model or tokenizer.json in {checkpoint_dir}"
    )


def discover_bpe_shadow_pairs(
    checkpoint_dir: Path | str,
    vocab_size: int,
) -> tuple[list[tuple[int, int]], str, str]:
    """Discover all same-script incomplete-tail cross-character BPE bridge pairs ``(M, P)``.

    Returns ``(pairs_sorted_by_M, tokenizer_format, tokenizer_sha256)``.
    """
    ckpt = Path(checkpoint_dir)
    fmt, tok_sha, vocab, byte_ranks, pair_ranks = _load_tokenizer_bpe_spec(ckpt, int(vocab_size))
    id_by_bytes = {raw: tid for tid, raw in vocab.items()}

    # Index incomplete-tail cross-character bridge tokens by (leading continuation byte, follower script).
    by_b0_script: dict[tuple[int, str], list[tuple[int, bytes]]] = defaultdict(list)
    for btid, braw in sorted(vocab.items()):
        if not _is_incomplete_cross_bridge(braw):
            continue
        tail = braw[1:]
        try:
            decoded, consumed = codecs.utf_8_decode(tail, "strict", False)
        except UnicodeDecodeError:
            continue
        rem_prefix = tail[consumed:]
        for rep in _representative_letters_for_utf8_prefix(rem_prefix, limit=6):
            fol = decoded + rep
            if not fol or not unicodedata.category(fol[0]).startswith("L"):
                continue
            sc_fol = _unicode_script_tag(fol[0])
            if sc_fol:
                by_b0_script[(braw[0], sc_fol)].append((btid, fol.encode("utf-8")))

    pairs: list[tuple[int, int]] = []
    for tid, raw in sorted(vocab.items()):
        if len(raw) < 2:
            continue
        p_raw = raw[:-1]
        ptid = id_by_bytes.get(p_raw)
        if ptid is None:
            continue
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if not (len(text) == 1 or (len(text) == 2 and text[0] == " ")):
            continue
        ch = text[-1]
        if ord(ch) < 0x80 or not unicodedata.category(ch).startswith("L"):
            continue
        sc = _unicode_script_tag(ch)
        cands = by_b0_script.get((raw[-1], sc))
        if not cands:
            continue
        for btid, fol_bytes in cands:
            seq = raw + fol_bytes
            if byte_ranks is not None:
                ids = _bpe_encode_tiktoken_bytes(seq, byte_ranks)
            else:
                assert pair_ranks is not None
                ids = _bpe_encode_hf_bytes(seq, pair_ranks, id_by_bytes)
            if len(ids) >= 2 and ids[0] == ptid and ids[1] == btid:
                pairs.append((tid, ptid))
                break

    pairs.sort(key=lambda pair: pair[0])
    validate_shadow_pairs(pairs, vocab, int(vocab_size))
    return pairs, fmt, tok_sha


def validate_shadow_pairs(
    pairs: list[tuple[int, int]],
    vocab: dict[int, bytes] | None,
    vocab_size: int,
) -> None:
    """Validate structural fail-closed invariants for discovered ``(M, P)`` pairs."""
    if len(pairs) > MAX_SHADOW_PAIRS:
        raise ValueError(
            f"Discovered {len(pairs)} BPE shadow pairs, exceeding MAX_SHADOW_PAIRS={MAX_SHADOW_PAIRS}"
        )
    m_seen: set[int] = set()
    p_seen: set[int] = set()
    prev_m = -1
    for m_tid, p_tid in pairs:
        if not (0 <= m_tid < vocab_size and 0 <= p_tid < vocab_size):
            raise ValueError(f"Shadow pair ({m_tid}, {p_tid}) out of vocabulary bounds [0, {vocab_size})")
        if m_tid <= prev_m:
            raise ValueError(f"Shadow pair M IDs must be strictly ascending: {m_tid} <= {prev_m}")
        prev_m = m_tid
        if vocab is not None:
            raw_m = vocab.get(m_tid, b"")
            raw_p = vocab.get(p_tid, b"")
            if not (len(raw_m) >= 2 and raw_m[:-1] == raw_p):
                raise ValueError(f"Shadow pair ({m_tid}, {p_tid}) violates 1-byte incomplete prefix invariant")
        m_seen.add(m_tid)
        p_seen.add(p_tid)
    if m_seen & p_seen:
        raise ValueError(f"Shadow pair M and P sets must be strictly disjoint, overlap={sorted(m_seen & p_seen)}")


def _pairs_digest(pairs: list[tuple[int, int]]) -> str:
    payload = b"".join(struct.pack("<ii", m, p) for m, p in pairs)
    return hashlib.sha256(payload).hexdigest()


def _check_finite_range(name: str, value: float, lo: float, hi: float, *, lo_strict: bool = False, hi_strict: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {value!r}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if (val <= lo if lo_strict else val < lo) or (val >= hi if hi_strict else val > hi):
        lo_br = "(" if lo_strict else "["
        hi_br = ")" if hi_strict else "]"
        raise ValueError(f"{name} must lie in {lo_br}{lo}, {hi}{hi_br}, got {value!r}")
    return val


@weight_container(("m_tids", "p_tids"))
@dataclass(frozen=True)
class BpeShadowGuardWeights:
    """Persistent weight container holding discovered ``(M, P)`` BPE split-prefix shadow pairs."""

    m_tids: torch.Tensor          # int32 [pad], padded with -1
    p_tids: torch.Tensor          # int32 [pad], padded with -1
    pair_count: int
    vocab_size: int
    penalty: float = DEFAULT_SHADOW_PENALTY
    gap_min: float = DEFAULT_SHADOW_GAP_MIN
    max_tail_r: float = DEFAULT_SHADOW_MAX_TAIL_R
    tokenizer_format: str = ""
    tokenizer_sha256: str = ""
    pairs_sha256: str = ""

    @property
    def enabled(self) -> bool:
        return self.pair_count > 0 and self.penalty < 0.0

    @property
    def pad_size(self) -> int:
        return int(self.m_tids.numel())

    def identity_descriptor(self) -> dict[str, object]:
        """Return a stable descriptor for salting preparation forward namespaces."""
        return {
            "algo": SHADOW_ALGO_VERSION,
            "pair_count": int(self.pair_count),
            "pairs_sha256": self.pairs_sha256[:16],
            "penalty": float(self.penalty),
            "gap_min": float(self.gap_min),
            "max_tail_r": float(self.max_tail_r),
        }

    @classmethod
    def from_pairs(
        cls,
        pairs: list[tuple[int, int]],
        device: torch.device | str,
        *,
        vocab_size: int,
        penalty: float = DEFAULT_SHADOW_PENALTY,
        gap_min: float = DEFAULT_SHADOW_GAP_MIN,
        max_tail_r: float = DEFAULT_SHADOW_MAX_TAIL_R,
        tokenizer_format: str = "explicit",
        tokenizer_sha256: str = "",
        persistent: bool = True,
    ) -> "BpeShadowGuardWeights":
        """Build a weight container directly from validated ``(M, P)`` token-ID pairs."""
        pen = _check_finite_range("penalty", penalty, -MAX_ABS_SHADOW_PENALTY, 0.0, hi_strict=True)
        gap = _check_finite_range("gap_min", gap_min, 0.0, MAX_SHADOW_GAP_MIN, lo_strict=True)
        tail_r = _check_finite_range("max_tail_r", max_tail_r, 0.0, MAX_SHADOW_TAIL_R)
        sorted_pairs = sorted(pairs, key=lambda pair: pair[0])
        validate_shadow_pairs(sorted_pairs, None, int(vocab_size))

        count = len(sorted_pairs)
        pad = max(SHADOW_MIN_PAD, triton.next_power_of_2(max(1, count)))
        m_list = [m for m, _ in sorted_pairs] + [-1] * (pad - count)
        p_list = [p for _, p in sorted_pairs] + [-1] * (pad - count)

        dev = torch.device(device)
        m_raw = torch.tensor(m_list, dtype=torch.int32, device=dev)
        p_raw = torch.tensor(p_list, dtype=torch.int32, device=dev)
        if persistent:
            m_tids = persistent_copy(m_raw)
            p_tids = persistent_copy(p_raw)
        else:
            m_tids = m_raw
            p_tids = p_raw
        record_numeric_tensor(m_tids)
        record_numeric_tensor(p_tids)

        return cls(
            m_tids=m_tids,
            p_tids=p_tids,
            pair_count=count,
            vocab_size=int(vocab_size),
            penalty=pen,
            gap_min=gap,
            max_tail_r=tail_r,
            tokenizer_format=tokenizer_format,
            tokenizer_sha256=tokenizer_sha256,
            pairs_sha256=_pairs_digest(sorted_pairs),
        )

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_dir: Path | str,
        device: torch.device | str,
        *,
        vocab_size: int,
        penalty: float = DEFAULT_SHADOW_PENALTY,
        gap_min: float = DEFAULT_SHADOW_GAP_MIN,
        max_tail_r: float = DEFAULT_SHADOW_MAX_TAIL_R,
        persistent: bool = True,
    ) -> "BpeShadowGuardWeights":
        """Discover BPE split-prefix shadow pairs from a checkpoint snapshot and store them on ``device``."""
        pairs, fmt, tok_sha = discover_bpe_shadow_pairs(checkpoint_dir, int(vocab_size))
        return cls.from_pairs(
            pairs,
            device,
            vocab_size=int(vocab_size),
            penalty=penalty,
            gap_min=gap_min,
            max_tail_r=max_tail_r,
            tokenizer_format=fmt,
            tokenizer_sha256=tok_sha,
            persistent=persistent,
        )


@dataclass(frozen=True)
class BpeShadowGuardScratch:
    """Invocation-local uninitialized reduction scratch for the three-pass shadow guard.

    Pass 1a unconditionally writes ``p_tid[row]`` (setting ``-1`` on rejection) and all
    row metadata whenever ``p_tid[row] >= 0``. Pass 1b exits immediately when ``p_tid < 0``
    and otherwise unconditionally writes all ``SHADOW_NUM_SPLITS`` partial slots before Pass 2
    reduces them. Using ``torch.empty`` lets TorchInductor alias these temporaries inside
    ``graph_pool`` with zero persistent VRAM.
    """

    invalid: torch.Tensor      # int32   [rows, SHADOW_NUM_SPLITS]
    part_r: torch.Tensor       # float32 [rows, SHADOW_NUM_SPLITS]
    part_h_lo: torch.Tensor    # float32 [rows, SHADOW_NUM_SPLITS]
    part_hp_lo: torch.Tensor   # float32 [rows, SHADOW_NUM_SPLITS]
    m_tid: torch.Tensor        # int32   [rows]
    p_tid: torch.Tensor        # int32   [rows]
    m_val: torch.Tensor        # float32 [rows]
    lp: torch.Tensor           # float32 [rows]
    lp_post: torch.Tensor      # float32 [rows]
    top_p: torch.Tensor        # float32 [rows]

    @classmethod
    def allocate(cls, rows: int, device: torch.device | str) -> "BpeShadowGuardScratch":
        if rows < 1:
            raise ValueError(f"BpeShadowGuardScratch requires rows >= 1, got {rows}")
        dev = torch.device(device)
        return cls(
            invalid=torch.empty((rows, SHADOW_NUM_SPLITS), dtype=torch.int32, device=dev),
            part_r=torch.empty((rows, SHADOW_NUM_SPLITS), dtype=torch.float32, device=dev),
            part_h_lo=torch.empty((rows, SHADOW_NUM_SPLITS), dtype=torch.float32, device=dev),
            part_hp_lo=torch.empty((rows, SHADOW_NUM_SPLITS), dtype=torch.float32, device=dev),
            m_tid=torch.empty((rows,), dtype=torch.int32, device=dev),
            p_tid=torch.empty((rows,), dtype=torch.int32, device=dev),
            m_val=torch.empty((rows,), dtype=torch.float32, device=dev),
            lp=torch.empty((rows,), dtype=torch.float32, device=dev),
            lp_post=torch.empty((rows,), dtype=torch.float32, device=dev),
            top_p=torch.empty((rows,), dtype=torch.float32, device=dev),
        )


def _validate_scratch(scratch: BpeShadowGuardScratch, rows: int) -> None:
    expected_2d = (rows, SHADOW_NUM_SPLITS)
    for name, tensor, shape in (
        ("invalid", scratch.invalid, expected_2d),
        ("part_r", scratch.part_r, expected_2d),
        ("part_h_lo", scratch.part_h_lo, expected_2d),
        ("part_hp_lo", scratch.part_hp_lo, expected_2d),
        ("m_tid", scratch.m_tid, (rows,)),
        ("p_tid", scratch.p_tid, (rows,)),
        ("m_val", scratch.m_val, (rows,)),
        ("lp", scratch.lp, (rows,)),
        ("lp_post", scratch.lp_post, (rows,)),
        ("top_p", scratch.top_p, (rows,)),
    ):
        if tuple(tensor.shape) != shape or not tensor.is_contiguous():
            raise ValueError(
                f"BpeShadowGuardScratch.{name} must be contiguous with shape {shape}, got {tuple(tensor.shape)}"
            )


def _validate_1d_contiguous(tensor: torch.Tensor, name: str, min_len: int) -> None:
    if tensor.ndim != 1 or not tensor.is_contiguous() or int(tensor.numel()) < min_len:
        raise ValueError(
            f"BPE shadow guard requires contiguous 1D {name} with length >= {min_len}, "
            f"got shape={tuple(tensor.shape)} stride={tensor.stride()}"
        )


def _validate_request_tables(requests) -> None:
    cap = int(requests.capacity)
    params = requests.parameters
    if params.ndim != 2 or int(params.shape[0]) < cap or int(params.shape[1]) < 6 or params.stride(1) != 1:
        raise ValueError(
            f"BPE shadow guard requires requests.parameters shape (>={cap}, >=6) with unit inner stride, "
            f"got shape={tuple(params.shape)} stride={params.stride()}"
        )
    for name in ("generation", "status", "generated_tokens", "max_new_tokens", "top_k", "grammar_enabled"):
        _validate_1d_contiguous(getattr(requests, name), f"requests.{name}", cap)


@triton.jit
def _bpe_shadow_prescan_body(
    row,
    row_active,
    safe_slot,
    async_mask_idx,
    logits_ptr,
    stride_row,
    m_tids_ptr,
    p_tids_ptr,
    req_params_ptr,
    param_stride,
    req_top_k_ptr,
    req_grammar_ptr,
    out_m_tid_ptr,
    out_p_tid_ptr,
    out_m_val_ptr,
    out_lp_ptr,
    out_lp_post_ptr,
    out_top_p_ptr,
    VOCAB_SIZE: tl.constexpr,
    SHADOW_PAD: tl.constexpr,
    SHADOW_PENALTY: tl.constexpr,
    SHADOW_GAP_MIN: tl.constexpr,
):
    # Gate strictly on unconstrained neutral nucleus decoding (temperature=1.0, 0 < top_p < 1).
    p_base = safe_slot.to(tl.int64) * param_stride
    temp = tl.load(req_params_ptr + p_base + 0, mask=row_active, other=0.0).to(tl.float32)
    top_p = tl.load(req_params_ptr + p_base + 1, mask=row_active, other=0.0).to(tl.float32)
    min_p = tl.load(req_params_ptr + p_base + 2, mask=row_active, other=1.0).to(tl.float32)
    rep_pen = tl.load(req_params_ptr + p_base + 3, mask=row_active, other=0.0).to(tl.float32)
    pres_pen = tl.load(req_params_ptr + p_base + 4, mask=row_active, other=1.0).to(tl.float32)
    freq_pen = tl.load(req_params_ptr + p_base + 5, mask=row_active, other=1.0).to(tl.float32)
    top_k = tl.load(req_top_k_ptr + safe_slot, mask=row_active, other=1).to(tl.int32)
    grammar_on = tl.load(req_grammar_ptr + safe_slot, mask=row_active, other=1).to(tl.int32)

    neutral = (
        row_active
        & (grammar_on == 0)
        & (async_mask_idx < 0)
        & (temp == 1.0)
        & (top_p > 0.0)
        & (top_p < 1.0)
        & (min_p == 0.0)
        & ((top_k <= 0) | (top_k >= VOCAB_SIZE))
        & (rep_pen == 1.0)
        & (pres_pen == 0.0)
        & (freq_pen == 0.0)
    )

    if neutral:
        row_base = row.to(tl.int64) * stride_row
        k_offs = tl.arange(0, SHADOW_PAD)
        m_ids = tl.load(m_tids_ptr + k_offs).to(tl.int32)
        p_ids = tl.load(p_tids_ptr + k_offs).to(tl.int32)
        valid_k = (m_ids >= 0) & (p_ids >= 0)
        safe_m = tl.where(valid_k, m_ids, 0).to(tl.int64)
        safe_p = tl.where(valid_k, p_ids, 0).to(tl.int64)

        neg_inf = float("-inf")
        pos_inf = float("inf")
        m_vals = tl.load(logits_ptr + row_base + safe_m, mask=valid_k, other=neg_inf).to(tl.float32)
        p_vals = tl.load(logits_ptr + row_base + safe_p, mask=valid_k, other=neg_inf).to(tl.float32)

        # Any NaN or +inf among paired entries aborts cleanly.
        pair_bad = tl.sum(
            tl.where(
                valid_k & ((m_vals != m_vals) | (m_vals == pos_inf) | (p_vals != p_vals) | (p_vals == pos_inf)),
                1,
                0,
            ),
            axis=0,
        )
        m_max = tl.max(tl.where(valid_k, m_vals, neg_inf), axis=0)
        is_win = valid_k & (m_vals == m_max)
        win_count = tl.sum(tl.where(is_win, 1, 0), axis=0)
        win_m_tid = tl.max(tl.where(is_win, m_ids, -1), axis=0)
        win_p_tid = tl.max(tl.where(is_win, p_ids, -1), axis=0)
        win_lp = tl.max(tl.where(is_win, p_vals, neg_inf), axis=0)

        # Exact storage-dtype rounding (e.g. BF16 RNE) of post-penalty logit for P*.
        lp_post = tl.cast(tl.cast(win_lp + SHADOW_PENALTY, logits_ptr.dtype.element_ty), tl.float32)

        pre_ok = (
            (pair_bad == 0)
            & (win_count == 1)
            & (win_m_tid >= 0)
            & (win_p_tid >= 0)
            & (m_max == m_max)
            & (m_max != neg_inf)
            & (m_max != pos_inf)
            & (win_lp == win_lp)
            & (win_lp != neg_inf)
            & (win_lp != pos_inf)
            & (lp_post == lp_post)
            & (lp_post != neg_inf)
            & (lp_post != pos_inf)
            & ((m_max - win_lp) >= SHADOW_GAP_MIN)
        )

        if pre_ok:
            tl.store(out_m_tid_ptr + row, win_m_tid)
            tl.store(out_p_tid_ptr + row, win_p_tid)
            tl.store(out_m_val_ptr + row, m_max)
            tl.store(out_lp_ptr + row, win_lp)
            tl.store(out_lp_post_ptr + row, lp_post)
            tl.store(out_top_p_ptr + row, top_p)
        else:
            tl.store(out_p_tid_ptr + row, tl.full((), -1, dtype=tl.int32))
    else:
        tl.store(out_p_tid_ptr + row, tl.full((), -1, dtype=tl.int32))


@triton.jit
def _bpe_shadow_prescan_slots_kernel(
    logits_ptr,
    stride_row,
    m_tids_ptr,
    p_tids_ptr,
    row_slot_ids_ptr,
    row_generations_ptr,
    live_rows_ptr,
    sample_enabled_ptr,
    row_mask_index_ptr,
    req_gen_ptr,
    req_status_ptr,
    req_generated_ptr,
    req_max_new_ptr,
    req_params_ptr,
    param_stride,
    req_top_k_ptr,
    req_grammar_ptr,
    out_m_tid_ptr,
    out_p_tid_ptr,
    out_m_val_ptr,
    out_lp_ptr,
    out_lp_post_ptr,
    out_top_p_ptr,
    CAPACITY: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    SHADOW_PAD: tl.constexpr,
    SHADOW_PENALTY: tl.constexpr,
    SHADOW_GAP_MIN: tl.constexpr,
    HAS_SAMPLE_ENABLED: tl.constexpr,
    HAS_ASYNC_GRAMMAR: tl.constexpr,
    MAX_PACKED_ROWS: tl.constexpr,
    RUNNING_STATE: tl.constexpr,
):
    row = tl.program_id(0)

    live_n = tl.load(live_rows_ptr).to(tl.int32)
    slot = tl.load(row_slot_ids_ptr + row).to(tl.int32)
    row_gen = tl.load(row_generations_ptr + row).to(tl.int64)
    in_bounds = (row < live_n) & (slot >= 0) & (slot < CAPACITY)
    if HAS_SAMPLE_ENABLED:
        s_en = tl.load(sample_enabled_ptr + row).to(tl.int32)
        in_bounds = in_bounds & (s_en != 0)
    safe_slot = tl.where(in_bounds, slot, 0)
    req_gen = tl.load(req_gen_ptr + safe_slot, mask=in_bounds, other=-1).to(tl.int64)
    req_st = tl.load(req_status_ptr + safe_slot, mask=in_bounds, other=0).to(tl.int32)
    req_g = tl.load(req_generated_ptr + safe_slot, mask=in_bounds, other=0).to(tl.int64)
    req_mn = tl.load(req_max_new_ptr + safe_slot, mask=in_bounds, other=0).to(tl.int64)
    row_active = in_bounds & (req_gen == row_gen) & (req_st == RUNNING_STATE) & (req_g < req_mn)

    if HAS_ASYNC_GRAMMAR:
        in_packed = row_active & (row < MAX_PACKED_ROWS)
        safe_packed = tl.where(in_packed, row, 0)
        async_mask_idx = tl.load(row_mask_index_ptr + safe_packed, mask=in_packed, other=-1).to(tl.int32)
    else:
        async_mask_idx = tl.full((), -1, dtype=tl.int32)

    _bpe_shadow_prescan_body(
        row, row_active, safe_slot, async_mask_idx,
        logits_ptr, stride_row, m_tids_ptr, p_tids_ptr,
        req_params_ptr, param_stride, req_top_k_ptr, req_grammar_ptr,
        out_m_tid_ptr, out_p_tid_ptr, out_m_val_ptr, out_lp_ptr, out_lp_post_ptr, out_top_p_ptr,
        VOCAB_SIZE=VOCAB_SIZE, SHADOW_PAD=SHADOW_PAD,
        SHADOW_PENALTY=SHADOW_PENALTY, SHADOW_GAP_MIN=SHADOW_GAP_MIN,
    )


@triton.jit
def _bpe_shadow_prescan_verify_kernel(
    logits_ptr,
    stride_row,
    m_tids_ptr,
    p_tids_ptr,
    row_slot_ids_ptr,
    row_generations_ptr,
    live_rows_ptr,
    lengths_ptr,
    token_requests_ptr,
    token_positions_ptr,
    row_offsets_ptr,
    row_mask_index_ptr,
    req_gen_ptr,
    req_status_ptr,
    req_generated_ptr,
    req_max_new_ptr,
    req_params_ptr,
    param_stride,
    req_top_k_ptr,
    req_grammar_ptr,
    out_m_tid_ptr,
    out_p_tid_ptr,
    out_m_val_ptr,
    out_lp_ptr,
    out_lp_post_ptr,
    out_top_p_ptr,
    BATCH: tl.constexpr,
    WIDTH: tl.constexpr,
    IS_COMPACT: tl.constexpr,
    CAPACITY: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    SHADOW_PAD: tl.constexpr,
    SHADOW_PENALTY: tl.constexpr,
    SHADOW_GAP_MIN: tl.constexpr,
    HAS_ASYNC_GRAMMAR: tl.constexpr,
    HAS_ROW_OFFSETS: tl.constexpr,
    MAX_PACKED_ROWS: tl.constexpr,
    RUNNING_STATE: tl.constexpr,
):
    row = tl.program_id(0)

    live_n = tl.load(live_rows_ptr).to(tl.int32)
    if IS_COMPACT:
        pos = tl.load(token_positions_ptr + row).to(tl.int64)
        lr = tl.load(token_requests_ptr + row).to(tl.int32)
        in_req = (pos >= 0) & (lr >= 0) & (lr < BATCH) & (lr < live_n)
        col = tl.full((), 0, dtype=tl.int32)
    else:
        lr = row // WIDTH
        col = row % WIDTH
        lr_valid = (lr >= 0) & (lr < BATCH) & (lr < live_n)
        safe_lr_0 = tl.where(lr_valid, lr, 0)
        qlen = tl.load(lengths_ptr + safe_lr_0, mask=lr_valid, other=0).to(tl.int32)
        in_req = lr_valid & (col < qlen)

    safe_lr = tl.where(in_req, lr, 0)
    slot = tl.load(row_slot_ids_ptr + safe_lr, mask=in_req, other=-1).to(tl.int32)
    row_gen = tl.load(row_generations_ptr + safe_lr, mask=in_req, other=-1).to(tl.int64)
    in_bounds = in_req & (slot >= 0) & (slot < CAPACITY)
    safe_slot = tl.where(in_bounds, slot, 0)
    req_gen = tl.load(req_gen_ptr + safe_slot, mask=in_bounds, other=-1).to(tl.int64)
    req_st = tl.load(req_status_ptr + safe_slot, mask=in_bounds, other=0).to(tl.int32)
    req_g = tl.load(req_generated_ptr + safe_slot, mask=in_bounds, other=0).to(tl.int64)
    req_mn = tl.load(req_max_new_ptr + safe_slot, mask=in_bounds, other=0).to(tl.int64)
    row_active = in_bounds & (req_gen == row_gen) & (req_st == RUNNING_STATE) & (req_g < req_mn)

    if HAS_ASYNC_GRAMMAR:
        if IS_COMPACT:
            packed_row = row.to(tl.int64)
        elif HAS_ROW_OFFSETS:
            row_base = tl.load(row_offsets_ptr + safe_lr, mask=row_active, other=-1).to(tl.int64)
            packed_row = row_base + col.to(tl.int64)
        else:
            packed_row = row.to(tl.int64)
        in_packed = row_active & (packed_row >= 0) & (packed_row < MAX_PACKED_ROWS)
        safe_packed = tl.where(in_packed, packed_row, 0)
        async_mask_idx = tl.load(row_mask_index_ptr + safe_packed, mask=in_packed, other=-1).to(tl.int32)
    else:
        async_mask_idx = tl.full((), -1, dtype=tl.int32)

    _bpe_shadow_prescan_body(
        row, row_active, safe_slot, async_mask_idx,
        logits_ptr, stride_row, m_tids_ptr, p_tids_ptr,
        req_params_ptr, param_stride, req_top_k_ptr, req_grammar_ptr,
        out_m_tid_ptr, out_p_tid_ptr, out_m_val_ptr, out_lp_ptr, out_lp_post_ptr, out_top_p_ptr,
        VOCAB_SIZE=VOCAB_SIZE, SHADOW_PAD=SHADOW_PAD,
        SHADOW_PENALTY=SHADOW_PENALTY, SHADOW_GAP_MIN=SHADOW_GAP_MIN,
    )


@triton.jit
def _bpe_shadow_scan_vocab_kernel(
    logits_ptr,
    stride_row,
    in_m_tid_ptr,
    in_p_tid_ptr,
    in_m_val_ptr,
    in_lp_ptr,
    in_lp_post_ptr,
    out_invalid_ptr,
    out_part_r_ptr,
    out_part_h_lo_ptr,
    out_part_hp_lo_ptr,
    VOCAB_SIZE: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_V: tl.constexpr,
    TIE_REL_EPS: tl.constexpr,
):
    row = tl.program_id(0)
    split_id = tl.program_id(1)

    # Single scalar early-exit on non-matching rows; Pass 2 also checks p_tid < 0 first.
    win_p_tid = tl.load(in_p_tid_ptr + row).to(tl.int32)
    if win_p_tid < 0:
        return

    win_m_tid = tl.load(in_m_tid_ptr + row).to(tl.int32)
    m_max = tl.load(in_m_val_ptr + row).to(tl.float32)
    win_lp = tl.load(in_lp_ptr + row).to(tl.float32)
    lp_post = tl.load(in_lp_post_ptr + row).to(tl.float32)

    dp = win_lp - m_max
    dpp = lp_post - m_max
    wp = tl.exp(dp)
    wpp = tl.exp(dpp)
    wp_hi_thr = wp * (1.0 + TIE_REL_EPS)
    wpp_hi_thr = wpp * (1.0 + TIE_REL_EPS)

    split_span = tl.cdiv(VOCAB_SIZE, NUM_SPLITS)
    v_start = split_id * split_span
    v_end = tl.minimum(v_start + split_span, VOCAB_SIZE)

    row_base = row.to(tl.int64) * stride_row
    slot_off = row.to(tl.int64) * NUM_SPLITS + split_id
    neg_inf = float("-inf")
    pos_inf = float("inf")

    acc_invalid = tl.full((), 0, dtype=tl.int32)
    acc_r = tl.full((), 0.0, dtype=tl.float32)
    acc_h_lo = tl.full((), 0.0, dtype=tl.float32)
    acc_hp_lo = tl.full((), 0.0, dtype=tl.float32)

    offs_base = tl.arange(0, BLOCK_V)
    for base in range(v_start, v_end, BLOCK_V):
        tids = base + offs_base
        in_slice = tids < v_end
        vals = tl.load(logits_ptr + row_base + tids.to(tl.int64), mask=in_slice, other=neg_inf).to(tl.float32)

        bad_val = in_slice & ((vals != vals) | (vals == pos_inf))
        is_m = in_slice & (tids == win_m_tid)
        is_p = in_slice & (tids == win_p_tid)
        other = in_slice & (~is_m)
        non_mp = other & (~is_p)

        beaten = other & (vals >= m_max)
        if tl.sum(tl.where(bad_val | beaten, 1, 0), axis=0) > 0:
            acc_invalid = tl.full((), 1, dtype=tl.int32)

        d = tl.where(other, vals - m_max, neg_inf)
        w = tl.where(other, tl.exp(d), 0.0)

        acc_r += tl.sum(tl.where(non_mp, w, 0.0), axis=0)
        # Strict lower-bound pre-guard: tokens strictly above P* (defeating boundary ties).
        strict_above_p = non_mp & (d > dp) & (w > wp_hi_thr)
        acc_h_lo += tl.sum(tl.where(strict_above_p, w, 0.0), axis=0)
        # Post-eviction strict lower bound: tokens strictly above post-penalty P*.
        strict_above_pp = non_mp & (d > dpp) & (w > wpp_hi_thr)
        acc_hp_lo += tl.sum(tl.where(strict_above_pp, w, 0.0), axis=0)

    tl.store(out_invalid_ptr + slot_off, acc_invalid)
    tl.store(out_part_r_ptr + slot_off, acc_r)
    tl.store(out_part_h_lo_ptr + slot_off, acc_h_lo)
    tl.store(out_part_hp_lo_ptr + slot_off, acc_hp_lo)


@triton.jit
def _bpe_shadow_apply_kernel(
    logits_ptr,
    stride_row,
    in_invalid_ptr,
    in_part_r_ptr,
    in_part_h_lo_ptr,
    in_part_hp_lo_ptr,
    in_m_val_ptr,
    in_p_tid_ptr,
    in_lp_ptr,
    in_lp_post_ptr,
    in_top_p_ptr,
    SHADOW_MAX_TAIL_R: tl.constexpr,
    BOUND_EPS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    row = tl.program_id(0)
    p_tid = tl.load(in_p_tid_ptr + row).to(tl.int32)
    if p_tid < 0:
        return

    s_offs = row.to(tl.int64) * NUM_SPLITS + tl.arange(0, NUM_SPLITS)
    any_inv = tl.sum(tl.load(in_invalid_ptr + s_offs).to(tl.int32), axis=0)
    if any_inv != 0:
        return

    tail_r = tl.sum(tl.load(in_part_r_ptr + s_offs).to(tl.float32), axis=0)
    if (tail_r != tail_r) | (tail_r > SHADOW_MAX_TAIL_R):
        return

    m_val = tl.load(in_m_val_ptr + row).to(tl.float32)
    lp = tl.load(in_lp_ptr + row).to(tl.float32)
    lp_post = tl.load(in_lp_post_ptr + row).to(tl.float32)
    top_p = tl.load(in_top_p_ptr + row).to(tl.float32)
    wp = tl.exp(lp - m_val)
    wpp = tl.exp(lp_post - m_val)

    z_pre = 1.0 + wp + tail_r
    z_post = 1.0 + wpp + tail_r
    h_lo = 1.0 + tl.sum(tl.load(in_part_h_lo_ptr + s_offs).to(tl.float32), axis=0)
    hp_lo = 1.0 + tl.sum(tl.load(in_part_hp_lo_ptr + s_offs).to(tl.float32), axis=0)

    pos_inf = float("inf")
    thr = top_p + BOUND_EPS
    fire = (
        (z_pre == z_pre) & (z_pre != pos_inf)
        & (z_post == z_post) & (z_post != pos_inf)
        & (h_lo == h_lo) & (hp_lo == hp_lo)
        & (h_lo < thr * z_pre)
        & (hp_lo > thr * z_post)
    )
    if fire:
        out_val = tl.cast(lp_post, logits_ptr.dtype.element_ty)
        tl.store(logits_ptr + row.to(tl.int64) * stride_row + p_tid.to(tl.int64), out_val)


def apply_bpe_shadow_guard_cpu_ref(
    logits: torch.Tensor,
    guard: BpeShadowGuardWeights,
    *,
    active_mask: list[bool],
    slot_indices: list[int],
    requests,
    async_row_mask_index: list[int] | None = None,
) -> torch.Tensor:
    """Reference CPU FP32 implementation matching the Triton three-pass shadow guard."""
    if not guard.enabled:
        return logits
    if logits.ndim != 2 or logits.shape[1] != guard.vocab_size:
        raise ValueError(f"Expected logits shape (rows, {guard.vocab_size}), got {tuple(logits.shape)}")
    if logits.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"BPE shadow guard requires BF16 or FP32 logits, got {logits.dtype}")
    if logits.stride(1) != 1:
        raise ValueError(f"BPE shadow guard requires unit inner stride on logits, got {logits.stride()}")

    rows = int(logits.shape[0])
    m_list = guard.m_tids[: guard.pair_count].tolist()
    p_list = guard.p_tids[: guard.pair_count].tolist()
    cap = int(requests.capacity)
    params_cpu = requests.parameters.detach().cpu().float()
    top_k_cpu = requests.top_k.detach().cpu().tolist()
    grammar_cpu = requests.grammar_enabled.detach().cpu().tolist()
    status_cpu = requests.status.detach().cpu().tolist()
    gen_cpu = requests.generated_tokens.detach().cpu().tolist()
    max_new_cpu = requests.max_new_tokens.detach().cpu().tolist()

    for r in range(rows):
        if not active_mask[r]:
            continue
        slot = int(slot_indices[r])
        if not (0 <= slot < cap):
            continue
        if status_cpu[slot] != RUNNING or gen_cpu[slot] >= max_new_cpu[slot]:
            continue
        if grammar_cpu[slot] != 0:
            continue
        if async_row_mask_index is not None and r < len(async_row_mask_index) and int(async_row_mask_index[r]) >= 0:
            continue
        temp, top_p, min_p, rep_pen, pres_pen, freq_pen = (float(x) for x in params_cpu[slot].tolist())
        tk = int(top_k_cpu[slot])
        if not (
            temp == 1.0
            and 0.0 < top_p < 1.0
            and min_p == 0.0
            and (tk <= 0 or tk >= guard.vocab_size)
            and rep_pen == 1.0
            and pres_pen == 0.0
            and freq_pen == 0.0
        ):
            continue

        row_f32 = logits[r].detach().cpu().float()
        if bool(torch.isnan(row_f32).any() or torch.isposinf(row_f32).any()):
            continue

        # Pre-scan paired tokens.
        m_vals = [float(row_f32[m].item()) for m in m_list]
        m_max = max(m_vals)
        if not math.isfinite(m_max):
            continue
        winners = [i for i, v in enumerate(m_vals) if v == m_max]
        if len(winners) != 1:
            continue
        wi = winners[0]
        m_tid, p_tid = m_list[wi], p_list[wi]
        lp = float(row_f32[p_tid].item())
        if not math.isfinite(lp) or (m_max - lp) < guard.gap_min:
            continue

        # Confirm unique global strict argmax.
        other_mask = torch.ones((guard.vocab_size,), dtype=torch.bool)
        other_mask[m_tid] = False
        if bool((row_f32[other_mask] >= m_max).any()):
            continue

        lp_post_t = torch.tensor(lp + guard.penalty, dtype=torch.float32).to(logits.dtype).float()
        lp_post = float(lp_post_t.item())
        if not math.isfinite(lp_post):
            continue

        dp = lp - m_max
        dpp = lp_post - m_max
        wp = math.exp(dp)
        wpp = math.exp(dpp)
        non_mp = other_mask.clone()
        non_mp[p_tid] = False
        d = row_f32[non_mp] - m_max
        w = torch.exp(d)

        tail_r = float(w.sum().item())
        if not math.isfinite(tail_r) or tail_r > guard.max_tail_r:
            continue

        z_pre = 1.0 + wp + tail_r
        z_post = 1.0 + wpp + tail_r
        h_lo = 1.0 + float(w[(d > dp) & (w > wp * (1.0 + SHADOW_TIE_REL_EPS))].sum().item())
        hp_lo = 1.0 + float(w[(d > dpp) & (w > wpp * (1.0 + SHADOW_TIE_REL_EPS))].sum().item())
        thr = top_p + SHADOW_BOUND_EPS
        if (
            math.isfinite(z_pre)
            and math.isfinite(z_post)
            and math.isfinite(h_lo)
            and math.isfinite(hp_lo)
            and h_lo < thr * z_pre
            and hp_lo > thr * z_post
        ):
            logits[r, p_tid] = torch.tensor(lp_post, dtype=torch.float32, device=logits.device).to(logits.dtype)
    return logits


def apply_bpe_shadow_guard_slots(
    logits: torch.Tensor,
    guard: BpeShadowGuardWeights | None,
    requests,
    row_slot_ids: torch.Tensor,
    row_generations: torch.Tensor,
    live_rows: torch.Tensor,
    *,
    sample_enabled: torch.Tensor | None = None,
    grammar_delivery=None,
    scratch: BpeShadowGuardScratch | None = None,
) -> torch.Tensor:
    """Apply the three-pass BPE split-prefix shadow guard in place to ``(rows, vocab_size)`` logits."""
    if guard is None or not guard.enabled:
        return logits
    if logits.ndim != 2 or logits.shape[1] != guard.vocab_size:
        raise ValueError(f"BPE shadow guard expected logits shape (rows, {guard.vocab_size}), got {tuple(logits.shape)}")
    if logits.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"BPE shadow guard requires BF16 or FP32 logits, got {logits.dtype}")
    if logits.stride(1) != 1:
        raise ValueError(f"BPE shadow guard requires unit inner stride on logits, got {logits.stride()}")

    rows = int(logits.shape[0])
    _validate_request_tables(requests)
    _validate_1d_contiguous(row_slot_ids, "row_slot_ids", rows)
    _validate_1d_contiguous(row_generations, "row_generations", rows)
    _validate_1d_contiguous(live_rows, "live_rows", 1)
    if sample_enabled is not None:
        _validate_1d_contiguous(sample_enabled, "sample_enabled", rows)

    has_async = grammar_delivery is not None
    if has_async:
        max_packed_rows = int(grammar_delivery.max_packed_rows)
        if max_packed_rows < rows:
            raise ValueError(
                f"grammar_delivery.max_packed_rows ({max_packed_rows}) must cover slots rows ({rows})"
            )
        rmi_ptr = grammar_delivery.row_mask_index
        _validate_1d_contiguous(rmi_ptr, "grammar_delivery.row_mask_index", max_packed_rows)
    else:
        max_packed_rows = 1
        rmi_ptr = live_rows  # unused when HAS_ASYNC_GRAMMAR=False

    if scratch is None:
        scratch = BpeShadowGuardScratch.allocate(rows, logits.device)
    _validate_scratch(scratch, rows)

    target_device, first_tensor = same_operand_device(
        logits,
        guard.m_tids,
        guard.p_tids,
        row_slot_ids,
        row_generations,
        live_rows,
        sample_enabled,
        rmi_ptr if has_async else None,
        requests.generation,
        requests.status,
        requests.generated_tokens,
        requests.max_new_tokens,
        requests.parameters,
        requests.top_k,
        requests.grammar_enabled,
        scratch.m_tid,
        scratch.p_tid,
        scratch.m_val,
        scratch.lp,
        scratch.lp_post,
        scratch.top_p,
        scratch.invalid,
        scratch.part_r,
        scratch.part_h_lo,
        scratch.part_hp_lo,
        op_name="apply_bpe_shadow_guard_slots",
    )

    se_ptr = sample_enabled if sample_enabled is not None else live_rows  # placeholder unused when HAS_SAMPLE_ENABLED=False
    with cuda_device_context(target_device, tensor=first_tensor):
        torch.library.wrap_triton(_bpe_shadow_prescan_slots_kernel)[(rows,)](
            logits,
            logits.stride(0),
            guard.m_tids,
            guard.p_tids,
            row_slot_ids,
            row_generations,
            live_rows,
            se_ptr,
            rmi_ptr,
            requests.generation,
            requests.status,
            requests.generated_tokens,
            requests.max_new_tokens,
            requests.parameters,
            requests.parameters.stride(0),
            requests.top_k,
            requests.grammar_enabled,
            scratch.m_tid,
            scratch.p_tid,
            scratch.m_val,
            scratch.lp,
            scratch.lp_post,
            scratch.top_p,
            CAPACITY=int(requests.capacity),
            VOCAB_SIZE=guard.vocab_size,
            SHADOW_PAD=guard.pad_size,
            SHADOW_PENALTY=float(guard.penalty),
            SHADOW_GAP_MIN=float(guard.gap_min),
            HAS_SAMPLE_ENABLED=sample_enabled is not None,
            HAS_ASYNC_GRAMMAR=has_async,
            MAX_PACKED_ROWS=max_packed_rows,
            RUNNING_STATE=int(RUNNING),
            num_warps=4,
        )
        torch.library.wrap_triton(_bpe_shadow_scan_vocab_kernel)[(rows, SHADOW_NUM_SPLITS)](
            logits,
            logits.stride(0),
            scratch.m_tid,
            scratch.p_tid,
            scratch.m_val,
            scratch.lp,
            scratch.lp_post,
            scratch.invalid,
            scratch.part_r,
            scratch.part_h_lo,
            scratch.part_hp_lo,
            VOCAB_SIZE=guard.vocab_size,
            NUM_SPLITS=SHADOW_NUM_SPLITS,
            BLOCK_V=SHADOW_SCAN_BLOCK_V,
            TIE_REL_EPS=float(SHADOW_TIE_REL_EPS),
            num_warps=4,
        )
        torch.library.wrap_triton(_bpe_shadow_apply_kernel)[(rows,)](
            logits,
            logits.stride(0),
            scratch.invalid,
            scratch.part_r,
            scratch.part_h_lo,
            scratch.part_hp_lo,
            scratch.m_val,
            scratch.p_tid,
            scratch.lp,
            scratch.lp_post,
            scratch.top_p,
            SHADOW_MAX_TAIL_R=float(guard.max_tail_r),
            BOUND_EPS=float(SHADOW_BOUND_EPS),
            NUM_SPLITS=SHADOW_NUM_SPLITS,
            num_warps=1,
        )
    return logits


def apply_bpe_shadow_guard_verify(
    logits: torch.Tensor,
    guard: BpeShadowGuardWeights | None,
    requests,
    row_slot_ids: torch.Tensor,
    row_generations: torch.Tensor,
    live_rows: torch.Tensor,
    *,
    batch: int,
    width: int,
    lengths: torch.Tensor,
    compact: bool = False,
    token_requests: torch.Tensor | None = None,
    token_positions: torch.Tensor | None = None,
    grammar_delivery=None,
    row_offsets: torch.Tensor | None = None,
    scratch: BpeShadowGuardScratch | None = None,
) -> torch.Tensor:
    """Apply the three-pass BPE split-prefix shadow guard in place to speculative verification logits.

    Supports both dense ``(batch * width, vocab_size)`` / ``(batch, width, vocab_size)`` layouts
    and compact ``(packed_tokens, vocab_size)`` layouts addressed by ``token_requests`` and
    ``token_positions``.
    """
    if guard is None or not guard.enabled:
        return logits
    logits_2d = logits.view(-1, logits.shape[-1]) if logits.ndim == 3 else logits
    if logits_2d.ndim != 2 or logits_2d.shape[1] != guard.vocab_size:
        raise ValueError(
            f"BPE shadow guard expected verify logits trailing dim {guard.vocab_size}, got {tuple(logits.shape)}"
        )
    if logits_2d.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"BPE shadow guard requires BF16 or FP32 logits, got {logits_2d.dtype}")
    if logits_2d.stride(1) != 1:
        raise ValueError(f"BPE shadow guard requires unit inner stride on logits, got {logits_2d.stride()}")

    rows = int(logits_2d.shape[0])
    _validate_request_tables(requests)
    _validate_1d_contiguous(row_slot_ids, "row_slot_ids", batch)
    _validate_1d_contiguous(row_generations, "row_generations", batch)
    _validate_1d_contiguous(live_rows, "live_rows", 1)
    _validate_1d_contiguous(lengths, "lengths", batch)

    if compact:
        if token_requests is None or token_positions is None:
            raise ValueError("compact verification requires token_requests and token_positions")
        _validate_1d_contiguous(token_requests, "token_requests", rows)
        _validate_1d_contiguous(token_positions, "token_positions", rows)
        tr_ptr = token_requests
        tp_ptr = token_positions
    else:
        if rows != batch * width:
            raise ValueError(f"dense verification expected {batch * width} rows, got {rows}")
        # Valid non-null placeholder pointers unused when IS_COMPACT=False.
        tr_ptr = lengths
        tp_ptr = row_generations

    has_async = grammar_delivery is not None
    has_row_offsets = has_async and (not compact) and row_offsets is not None
    if has_async:
        max_packed_rows = int(grammar_delivery.max_packed_rows)
        if max_packed_rows < 1:
            raise ValueError(f"grammar_delivery.max_packed_rows must be positive, got {max_packed_rows}")
        rmi_ptr = grammar_delivery.row_mask_index
        _validate_1d_contiguous(rmi_ptr, "grammar_delivery.row_mask_index", max_packed_rows)
        if has_row_offsets:
            _validate_1d_contiguous(row_offsets, "row_offsets", batch)
            ro_ptr = row_offsets
        else:
            ro_ptr = lengths  # unused when HAS_ROW_OFFSETS=False
    else:
        max_packed_rows = 1
        rmi_ptr = live_rows
        ro_ptr = lengths

    if scratch is None:
        scratch = BpeShadowGuardScratch.allocate(rows, logits_2d.device)
    _validate_scratch(scratch, rows)

    target_device, first_tensor = same_operand_device(
        logits_2d,
        guard.m_tids,
        guard.p_tids,
        row_slot_ids,
        row_generations,
        live_rows,
        lengths,
        token_requests if compact else None,
        token_positions if compact else None,
        row_offsets if has_row_offsets else None,
        rmi_ptr if has_async else None,
        requests.generation,
        requests.status,
        requests.generated_tokens,
        requests.max_new_tokens,
        requests.parameters,
        requests.top_k,
        requests.grammar_enabled,
        scratch.m_tid,
        scratch.p_tid,
        scratch.m_val,
        scratch.lp,
        scratch.lp_post,
        scratch.top_p,
        scratch.invalid,
        scratch.part_r,
        scratch.part_h_lo,
        scratch.part_hp_lo,
        op_name="apply_bpe_shadow_guard_verify",
    )

    with cuda_device_context(target_device, tensor=first_tensor):
        torch.library.wrap_triton(_bpe_shadow_prescan_verify_kernel)[(rows,)](
            logits_2d,
            logits_2d.stride(0),
            guard.m_tids,
            guard.p_tids,
            row_slot_ids,
            row_generations,
            live_rows,
            lengths,
            tr_ptr,
            tp_ptr,
            ro_ptr,
            rmi_ptr,
            requests.generation,
            requests.status,
            requests.generated_tokens,
            requests.max_new_tokens,
            requests.parameters,
            requests.parameters.stride(0),
            requests.top_k,
            requests.grammar_enabled,
            scratch.m_tid,
            scratch.p_tid,
            scratch.m_val,
            scratch.lp,
            scratch.lp_post,
            scratch.top_p,
            BATCH=int(batch),
            WIDTH=int(width),
            IS_COMPACT=bool(compact),
            CAPACITY=int(requests.capacity),
            VOCAB_SIZE=guard.vocab_size,
            SHADOW_PAD=guard.pad_size,
            SHADOW_PENALTY=float(guard.penalty),
            SHADOW_GAP_MIN=float(guard.gap_min),
            HAS_ASYNC_GRAMMAR=has_async,
            HAS_ROW_OFFSETS=has_row_offsets,
            MAX_PACKED_ROWS=max_packed_rows,
            RUNNING_STATE=int(RUNNING),
            num_warps=4,
        )
        torch.library.wrap_triton(_bpe_shadow_scan_vocab_kernel)[(rows, SHADOW_NUM_SPLITS)](
            logits_2d,
            logits_2d.stride(0),
            scratch.m_tid,
            scratch.p_tid,
            scratch.m_val,
            scratch.lp,
            scratch.lp_post,
            scratch.invalid,
            scratch.part_r,
            scratch.part_h_lo,
            scratch.part_hp_lo,
            VOCAB_SIZE=guard.vocab_size,
            NUM_SPLITS=SHADOW_NUM_SPLITS,
            BLOCK_V=SHADOW_SCAN_BLOCK_V,
            TIE_REL_EPS=float(SHADOW_TIE_REL_EPS),
            num_warps=4,
        )
        torch.library.wrap_triton(_bpe_shadow_apply_kernel)[(rows,)](
            logits_2d,
            logits_2d.stride(0),
            scratch.invalid,
            scratch.part_r,
            scratch.part_h_lo,
            scratch.part_hp_lo,
            scratch.m_val,
            scratch.p_tid,
            scratch.lp,
            scratch.lp_post,
            scratch.top_p,
            SHADOW_MAX_TAIL_R=float(guard.max_tail_r),
            BOUND_EPS=float(SHADOW_BOUND_EPS),
            NUM_SPLITS=SHADOW_NUM_SPLITS,
            num_warps=1,
        )
    return logits
