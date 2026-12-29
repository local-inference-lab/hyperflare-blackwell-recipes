# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit, TRITON_INTERPRET=1, contract, and optional CUDA parity tests for BpeShadowGuard."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from ignition.components.sampling import DeviceRequestState, FINISHED, RUNNING
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope
from ignition.preparation.rebuild_manifest import CONTAINER_FIELDS, declare_weights, declared_views
import pytest
import torch

from hyperflare_recipes.components.bpe_shadow_guard import (
    BpeShadowGuardScratch,
    BpeShadowGuardWeights,
    SHADOW_ALGO_VERSION,
    _representative_letters_for_utf8_prefix,
    _unicode_script_tag,
    apply_bpe_shadow_guard_cpu_ref,
    apply_bpe_shadow_guard_slots,
    apply_bpe_shadow_guard_verify,
    discover_bpe_shadow_pairs,
    validate_shadow_pairs,
)
from hyperflare_recipes.parameters import BpeShadowGuardParameters
from hyperflare_recipes.recipes.kimi3.recipe import Kimi3Parameters
from hyperflare_recipes.recipes.kimi31.recipe import Kimi31Parameters

_RUN_CUDA = os.environ.get("FLARE_RUN_CUDA_TESTS") == "1" and torch.cuda.is_available()


def _gpt2_byte_to_unicode() -> dict[int, str]:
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
    return {b: chr(c) for b, c in zip(bs, cs)}


def _set_slot(
    req: DeviceRequestState,
    slot: int,
    *,
    gen: int = 1,
    status: int = RUNNING,
    generated: int = 0,
    max_new: int = 64,
    temp: float = 1.0,
    top_p: float = 0.95,
    min_p: float = 0.0,
    rep: float = 1.0,
    pres: float = 0.0,
    freq: float = 0.0,
    top_k: int = -1,
    grammar: int = 0,
) -> None:
    req.generation[slot] = gen
    req.status[slot] = status
    req.generated_tokens[slot] = generated
    req.max_new_tokens[slot] = max_new
    req.parameters[slot] = torch.tensor(
        [temp, top_p, min_p, rep, pres, freq],
        dtype=torch.float32,
        device=req.parameters.device,
    )
    req.top_k[slot] = top_k
    req.grammar_enabled[slot] = grammar


def _assert_bit_exact(actual: torch.Tensor, expected: torch.Tensor, label: str) -> None:
    a = actual.detach().cpu()
    e = expected.detach().cpu()
    if a.dtype == torch.bfloat16:
        assert torch.equal(a.view(torch.int16), e.view(torch.int16)), f"{label}: BF16 mismatch"
    else:
        assert torch.equal(a.view(torch.int32), e.view(torch.int32)), f"{label}: FP32 mismatch"


def test_representative_letters_multi_script_lead_bytes() -> None:
    """Multi-script UTF-8 lead bytes must return representatives for every covered script."""
    ea_scripts = {_unicode_script_tag(ch) for ch in _representative_letters_for_utf8_prefix(b"\xea", limit=6)}
    assert {"YI", "HANGUL"} <= ea_scripts, ea_scripts

    e0_scripts = {_unicode_script_tag(ch) for ch in _representative_letters_for_utf8_prefix(b"\xe0", limit=6)}
    assert {"DEVANAGARI", "BENGALI", "TAMIL", "THAI", "TIBETAN"} <= e0_scripts, e0_scripts

    e1_scripts = {_unicode_script_tag(ch) for ch in _representative_letters_for_utf8_prefix(b"\xe1", limit=6)}
    assert {"HANGUL", "ETHIOPIC", "KHMER", "LATIN"} <= e1_scripts, e1_scripts


def test_discover_tiktoken_same_script_incomplete_bridge_only(tmp_path: Path) -> None:
    # Base 256 byte tokens plus targeted multi-byte tokens and bridges:
    #   - Hangul ' 무' (20 eb ac b4) with prefix ' \xeb\xac' (20 eb ac) and incomplete bridge b4 eb
    #   - Hangul '무'  (eb ac b4)    with prefix '\xeb\xac'  (eb ac)    and incomplete bridge b4 eb
    #   - Hangul '가'  (ea b0 80)    with prefix '\xea\xb0'  (ea b0)    and incomplete 0xEA bridge 80 ea
    #   - Hangul '되'  (eb 90 98)    with complete-tail bridge 98 eb 8b a4 (must be EXCLUDED!)
    #   - Greek  'δ'   (ce b4)       ending in b4 (cross-script vs Hangul b4 eb -> must be EXCLUDED!)
    #   - Bengali digit '৯' (e0 a7 af) with incomplete bridge af e0 a6 (digit, not letter -> EXCLUDED!)
    entries: list[tuple[bytes, int]] = [(bytes([b]), b) for b in range(256)]
    extra = [
        (b"\xb4\xeb", 300),                    # incomplete-tail Hangul bridge (b4 + lead eb)
        (b"\x80\xea", 301),                    # incomplete-tail Hangul bridge (80 + multi-script lead ea)
        (b"\x98\xeb\x8b\xa4", 302),            # complete-tail bridge (98 + '다'), must NOT trigger
        (b"\xaf\xe0\xa6", 303),                # incomplete-tail Bengali bridge
        (b"\xeb\xac", 310),                    # P('무')
        (b" \xeb\xac", 311),                   # P(' 무')
        (b"\xea\xb0", 312),                    # P('가')
        (b"\xeb\x90", 313),                    # P('되')
        (b"\xe0\xa7", 314),                    # P('৯')
        ("무".encode("utf-8"), 400),           # M1 -> P=310 via B=300
        (" 무".encode("utf-8"), 401),          # M2 -> P=311 via B=300
        ("가".encode("utf-8"), 402),           # M3 -> P=312 via B=301 (0xEA multi-script lead byte!)
        ("되".encode("utf-8"), 403),           # complete-tail bridge only -> excluded
        ("δ".encode("utf-8"), 404),            # Greek ending in 0xb4 -> cross-script -> excluded
        ("৯".encode("utf-8"), 405),            # Bengali digit -> non-letter -> excluded
    ]
    entries.extend(extra)
    lines = [f"{base64.b64encode(raw).decode('ascii')} {tid}" for raw, tid in entries]
    (tmp_path / "tiktoken.model").write_text("\n".join(lines) + "\n", encoding="utf-8")

    pairs, fmt, digest = discover_bpe_shadow_pairs(tmp_path, vocab_size=512)
    assert fmt == "tiktoken"
    assert len(digest) == 64
    assert pairs == [(400, 310), (401, 311), (402, 312)]


def test_discover_hf_tokenizer_json_shared_prefix_and_formats(tmp_path: Path) -> None:
    b2u = _gpt2_byte_to_unicode()

    def enc_b(raw: bytes) -> str:
        return "".join(b2u[b] for b in raw)

    vocab: dict[str, int] = {enc_b(bytes([b])): b for b in range(256)}
    # Two Hebrew letters 'ח' (d7 97) and 'פ' (d7 a4) sharing the same 1-byte prefix P = 0xd7 (tid=215),
    # split by incomplete-tail Hebrew bridges 97 d7 and a4 d7.
    # Also CJK '惫' (e6 83 ab) -> prefix e6 83 via incomplete-tail CJK bridge ab e7 97.
    next_id = 256
    merges: list[object] = []

    def add_tok(raw: bytes) -> int:
        nonlocal next_id
        s = enc_b(raw)
        if s not in vocab:
            vocab[s] = next_id
            next_id += 1
        return vocab[s]

    p_cjk = add_tok(b"\xe6\x83")
    b_heb1 = add_tok(b"\x97\xd7")
    b_heb2 = add_tok(b"\xa4\xd7")
    add_tok(b"\xab\xe7")
    b_cjk = add_tok(b"\xab\xe7\x97")
    m_heb1 = add_tok("ח".encode("utf-8"))
    m_heb2 = add_tok("פ".encode("utf-8"))
    m_cjk = add_tok("惫".encode("utf-8"))

    # Earlier merge ranks for bridges than full letters so BPE splits M + follower into [P, B, ...].
    merges.extend([
        [enc_b(b"\xe6"), enc_b(b"\x83")],         # list format
        f"{enc_b(b'\x97')} {enc_b(b'\xd7')}",     # string format
        [enc_b(b"\xa4"), enc_b(b"\xd7")],
        [enc_b(b"\xab"), enc_b(b"\xe7")],
        [enc_b(b"\xab\xe7"), enc_b(b"\x97")],
        [enc_b(b"\xd7"), enc_b(b"\x97")],
        [enc_b(b"\xd7"), enc_b(b"\xa4")],
        [enc_b(b"\xe6\x83"), enc_b(b"\xab")],
    ])
    spec = {
        "model": {"type": "BPE", "vocab": vocab, "merges": merges},
        "added_tokens": [{"id": 999, "content": "<|special|>", "special": True}],
    }
    (tmp_path / "tokenizer.json").write_text(json.dumps(spec), encoding="utf-8")

    pairs, fmt, _ = discover_bpe_shadow_pairs(tmp_path, vocab_size=1024)
    assert fmt == "tokenizer_json"
    p_heb = vocab[enc_b(b"\xd7")]
    assert pairs == sorted([(m_heb1, p_heb), (m_heb2, p_heb), (m_cjk, p_cjk)])
    assert b_heb1 not in {m for m, _ in pairs} and b_heb2 not in {m for m, _ in pairs} and b_cjk not in {m for m, _ in pairs}


def test_validation_and_weight_container_declare_weights() -> None:
    with pytest.raises(ValueError, match="disjoint"):
        validate_shadow_pairs([(10, 20), (20, 30)], None, 64)
    with pytest.raises(ValueError, match="bounds"):
        validate_shadow_pairs([(10, 64)], None, 64)
    with pytest.raises(ValueError, match="ascending"):
        validate_shadow_pairs([(20, 5), (10, 6)], None, 64)

    # Verify single-arg persistent_copy and @weight_container registration with real declare_weights.
    w = BpeShadowGuardWeights.from_pairs(
        [(100, 50), (120, 50)],
        torch.device("cpu"),
        vocab_size=256,
        persistent=True,
    )
    assert w.enabled and w.pair_count == 2 and w.pad_size == 16
    assert w.identity_descriptor()["algo"] == SHADOW_ALGO_VERSION

    @dataclass(frozen=True)
    class _DummyRoot:
        bpe_shadow_guard: BpeShadowGuardWeights

    decl = declare_weights(_DummyRoot(bpe_shadow_guard=w), components=("bpe_shadow_guard",))
    assert ("bpe_shadow_guard", "bpe_shadow_guard") in decl.components
    key = f"{BpeShadowGuardWeights.__module__}.{BpeShadowGuardWeights.__qualname__}"
    assert CONTAINER_FIELDS.get(key) == ("m_tids", "p_tids")
    views = declared_views(decl)
    view_names = [v[0] for v in views]
    assert view_names == ["weights.bpe_shadow_guard.m_tids", "weights.bpe_shadow_guard.p_tids"]

    # Empty pair list yields a clean disabled no-op guard.
    w_empty = BpeShadowGuardWeights.from_pairs([], torch.device("cpu"), vocab_size=256, persistent=False)
    assert not w_empty.enabled and w_empty.pair_count == 0


def test_parameters_validation_and_scope() -> None:
    p_default = BpeShadowGuardParameters()
    assert not p_default.enabled
    ctx_empty = ParameterContext(explicit_flags=frozenset())
    p_default.validate(ctx_empty)

    # Dependent flag without --bpe-shadow-guard must fail closed with UsageError.
    with pytest.raises(UsageError, match="require --bpe-shadow-guard"):
        p_default.validate(ParameterContext(explicit_flags=frozenset({"--bpe-shadow-penalty"})))
    with pytest.raises(UsageError, match="require --bpe-shadow-guard"):
        BpeShadowGuardParameters(enabled=False, gap_min=2.0).validate(ctx_empty)

    # Out-of-range / non-finite bounds rejected in __post_init__.
    with pytest.raises(ValueError):
        BpeShadowGuardParameters(enabled=True, penalty=0.0)
    with pytest.raises(ValueError):
        BpeShadowGuardParameters(enabled=True, gap_min=0.0)
    with pytest.raises(ValueError):
        BpeShadowGuardParameters(enabled=True, max_tail_r=1.0)
    with pytest.raises(ValueError):
        BpeShadowGuardParameters(enabled=True, penalty=float("nan"))

    # Enabled field must carry TARGET_WEIGHT scope so --reuse-weights never mixes guarded/unguarded cores.
    field_meta = BpeShadowGuardParameters.__dataclass_fields__["enabled"].metadata
    assert field_meta["ignition_param_spec"].scope is ParameterScope.TARGET_WEIGHT

    # Both Kimi3Parameters and Kimi31Parameters expose bpe_shadow_guard disabled by default.
    assert Kimi3Parameters().bpe_shadow_guard.enabled is False
    assert Kimi31Parameters().bpe_shadow_guard.enabled is False


def _run_kernel_parity_suite(device: torch.device, *, vocab_size: int = 4096) -> None:
    """Exercise slots (with and without sample_enabled), dense verify, and compact verify bit-exact."""
    # Pairs include two M tokens sharing P=50 (testing both dominant and tied shared-P cases).
    pairs = [(100, 50), (120, 50), (200, 60)]
    guard = BpeShadowGuardWeights.from_pairs(
        pairs,
        device,
        vocab_size=vocab_size,
        penalty=-8.0,
        gap_min=1.25,
        max_tail_r=0.25,
        persistent=False,
    )

    for dtype in (torch.bfloat16, torch.float32):
        # 20 rows covering positives, boundaries, deadzone, ties, post-eviction guard, tail cap,
        # NaN, dynamic top_p (0.90 fires, 1.0 skips), neutral gates, and sample_enabled=0.
        nrows = 20
        req = DeviceRequestState.allocate(device, vocab_size=vocab_size, capacity=nrows)
        for s in range(nrows):
            _set_slot(req, s, gen=10 + s)

        # Configure dynamic top_p and non-neutral / inactive rows 11..19:
        _set_slot(req, 11, gen=21, grammar=1)                    # grammar enabled -> NO FIRE
        _set_slot(req, 12, gen=22, temp=0.8)                     # temp != 1.0 -> NO FIRE
        _set_slot(req, 13, gen=23, top_p=1.0)                    # top_p == 1.0 (no nucleus truncation) -> NO FIRE
        _set_slot(req, 14, gen=24, min_p=0.05)                   # min_p != 0.0 -> NO FIRE
        _set_slot(req, 15, gen=25, top_k=50)                     # 0 < top_k < vocab -> NO FIRE
        _set_slot(req, 16, gen=26, rep=1.1)                      # rep_pen != 1.0 -> NO FIRE
        _set_slot(req, 17, gen=27, status=FINISHED)              # FINISHED -> NO FIRE
        _set_slot(req, 18, gen=28, top_p=0.90)                   # dynamic top_p=0.90 -> FIRE when M<0.90
        _set_slot(req, 19, gen=29, top_p=0.95)                   # eligible row gated off ONLY by sample_en[19]=0

        base = torch.full((nrows, vocab_size), -30.0, dtype=dtype, device=device)
        # r0: canonical FIRE (gap=2.75, small tail, top_p=0.95)
        base[0, 100], base[0, 50], base[0, 500] = 0.0, -2.75, math.log(0.01)
        # r1: exact gap=1.25 boundary -> FIRE
        base[1, 100], base[1, 50] = 0.0, -1.25
        # r2: 1 BF16 quantum below gap_min (gap=1.125) -> BLOCKED
        base[2, 100], base[2, 50] = 0.0, -1.125
        # r3: boundary deadzone [0.9499, 0.9500) where M mass = 0.94992 -> MUST FIRE
        base[3, 100], base[3, 50] = 0.0, math.log(0.05272)
        # r4: boundary probability tie (d_other == d_p) with M mass ~0.90 -> MUST FIRE
        base[4, 100], base[4, 50], base[4, 500] = 0.0, -2.75, -2.75
        # r5: already evicted pre-intervention (M mass > 0.98) -> 0-ULP NO-OP
        base[5, 100], base[5, 50] = 0.0, -4.5
        # r6: post-eviction soundness block (many small tail tokens keep P* inside 0.95 even after -8.0) -> BLOCKED
        base[6].fill_(float("-inf"))
        base[6, 100], base[6, 50] = 10.0, 8.0
        base[6, 1000:2500] = 2.0 ** -30
        # r7: tail mass R > 0.25 -> BLOCKED
        base[7, 100], base[7, 50], base[7, 500] = 0.0, -2.75, math.log(0.30)
        # r8: shared P=50 with two M tokens tied (100 and 120) -> BLOCKED
        base[8, 100], base[8, 120], base[8, 50] = 0.0, 0.0, -2.75
        # r9: non-paired global argmax beats M -> BLOCKED
        base[9, 500], base[9, 100], base[9, 50] = 0.5, 0.0, -2.75
        # r10: NaN elsewhere in row -> BLOCKED
        base[10, 100], base[10, 50], base[10, vocab_size - 1] = 0.0, -2.75, float("nan")
        # r11..17: valid fire-eligible logits gated off by neutral/status checks -> ALL BLOCKED
        for r in range(11, 18):
            base[r, 200], base[r, 60] = 0.0, -2.75
        # r18: top_p=0.90 with M mass ~0.88 (inside 0.90 nucleus!) -> MUST FIRE
        base[18, 200], base[18, 60] = 0.0, -2.0
        # r19: fire-eligible logits gated off exclusively by sample_enabled=0 -> BLOCKED when sample_enabled passed,
        #      MUST FIRE when sample_enabled=None (PreparedResume path)
        base[19, 200], base[19, 60] = 0.0, -2.75

        slot_ids = torch.arange(nrows, dtype=torch.int32, device=device)
        row_gens = torch.tensor([10 + r for r in range(nrows)], dtype=torch.int64, device=device)
        live = torch.tensor([nrows], dtype=torch.int32, device=device)
        sample_en = torch.ones((nrows,), dtype=torch.int32, device=device)
        sample_en[19] = 0

        # Poison scratch with NaN / sentinel values to prove zero stale-scratch dependence.
        sc = BpeShadowGuardScratch.allocate(nrows, device)
        sc.part_r.fill_(float("nan"))
        sc.part_h_lo.fill_(float("nan"))
        sc.part_hp_lo.fill_(float("nan"))
        sc.invalid.fill_(0)
        sc.m_tid.fill_(100)
        sc.p_tid.fill_(50)
        sc.m_val.fill_(float("nan"))
        sc.lp.fill_(float("nan"))
        sc.lp_post.fill_(float("nan"))
        sc.top_p.fill_(float("nan"))

        # 1) With sample_enabled (PreparedGeneration path): row 19 must NOT fire.
        out_triton = base.clone()
        apply_bpe_shadow_guard_slots(
            out_triton, guard, req, slot_ids, row_gens, live, sample_enabled=sample_en, scratch=sc,
        )
        out_ref = base.clone()
        apply_bpe_shadow_guard_cpu_ref(
            out_ref,
            guard,
            active_mask=[bool(sample_en[r].item()) for r in range(nrows)],
            slot_indices=list(range(nrows)),
            requests=req,
        )
        for r in range(nrows):
            _assert_bit_exact(out_triton[r], out_ref[r], f"slots-{dtype}-r{r}")

        for r in (0, 1, 3, 4):
            assert float(out_triton[r, 50].float().item()) < float(base[r, 50].float().item()) - 7.5, f"r{r} did not fire"
        assert float(out_triton[18, 60].float().item()) < float(base[18, 60].float().item()) - 7.5, "r18 (top_p=0.90) did not fire"
        for r in (2, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19):
            _assert_bit_exact(out_triton[r], base[r], f"slots-noop-{dtype}-r{r}")

        # 2) With sample_enabled=None and invocation-local scratch=None (PreparedResume path): row 19 MUST fire.
        out_resume = base.clone()
        apply_bpe_shadow_guard_slots(
            out_resume, guard, req, slot_ids, row_gens, live, sample_enabled=None, scratch=None,
        )
        out_resume_ref = base.clone()
        apply_bpe_shadow_guard_cpu_ref(
            out_resume_ref,
            guard,
            active_mask=[True] * nrows,
            slot_indices=list(range(nrows)),
            requests=req,
        )
        for r in range(nrows):
            _assert_bit_exact(out_resume[r], out_resume_ref[r], f"resume-{dtype}-r{r}")
        assert float(out_resume[19, 60].float().item()) < float(base[19, 60].float().item()) - 7.5, "r19 resume did not fire"

        # 3) Verify dense (b=2, w=3) and compact (packed=4) layouts with invocation-local scratch.
        b, w = 2, 3
        lengths = torch.tensor([2, 1], dtype=torch.int32, device=device)
        dense_logits = torch.full((b, w, vocab_size), -30.0, dtype=dtype, device=device)
        dense_logits[:, :, 100] = 0.0
        dense_logits[:, :, 50] = -2.75
        dense_slots = torch.tensor([0, 1], dtype=torch.int32, device=device)
        dense_gens = torch.tensor([10, 11], dtype=torch.int64, device=device)
        dense_live = torch.tensor([2], dtype=torch.int32, device=device)
        apply_bpe_shadow_guard_verify(
            dense_logits, guard, req, dense_slots, dense_gens, dense_live,
            batch=b, width=w, lengths=lengths, compact=False,
        )
        for lr, qlen in enumerate((2, 1)):
            for col in range(w):
                fired = float(dense_logits[lr, col, 50].float().item()) < -10.0
                assert fired == (col < qlen), f"dense ({lr},{col}) fired={fired} expected={col < qlen}"

        packed = 4
        compact_logits = torch.full((packed, vocab_size), -30.0, dtype=dtype, device=device)
        compact_logits[:, 100] = 0.0
        compact_logits[:, 50] = -2.75
        tok_reqs = torch.tensor([0, 0, 1, 0], dtype=torch.int64, device=device)
        tok_pos = torch.tensor([10, 11, 5, -1], dtype=torch.int64, device=device)  # row 3 inactive
        apply_bpe_shadow_guard_verify(
            compact_logits, guard, req, dense_slots, dense_gens, dense_live,
            batch=b, width=w, lengths=lengths, compact=True,
            token_requests=tok_reqs, token_positions=tok_pos,
        )
        for t, expect_fire in enumerate((True, True, True, False)):
            fired = float(compact_logits[t, 50].float().item()) < -10.0
            assert fired == expect_fire, f"compact t={t} fired={fired} expected={expect_fire}"


def test_triton_interpret_bit_exact_parity() -> None:
    """Run all Triton kernels under TRITON_INTERPRET=1 in a clean subprocess for bit-exact CPU parity."""
    code = (
        "import torch\n"
        "from tests.components.test_bpe_shadow_guard import (\n"
        "    _run_async_grammar_gating_suite,\n"
        "    _run_kernel_parity_suite,\n"
        ")\n"
        "_run_kernel_parity_suite(torch.device('cpu'), vocab_size=4096)\n"
        "_run_async_grammar_gating_suite(torch.device('cpu'), vocab=256)\n"
        "print('TRITON_INTERPRET_PARITY_OK')\n"
    )
    env = {**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""}
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"TRITON_INTERPRET=1 failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "TRITON_INTERPRET_PARITY_OK" in proc.stdout


@pytest.mark.skipif(not _RUN_CUDA, reason="set FLARE_RUN_CUDA_TESTS=1 with CUDA available")
def test_cuda_parity_compile_and_graph_replay() -> None:
    dev = torch.device("cuda", 0)
    _run_kernel_parity_suite(dev, vocab_size=4096)

    # Full-graph torch.compile + CUDA Graph capture/replay using invocation-local torch.empty scratch.
    vocab = 4096
    guard = BpeShadowGuardWeights.from_pairs([(100, 50)], dev, vocab_size=vocab, persistent=True)
    req = DeviceRequestState.allocate(dev, vocab_size=vocab, capacity=1)
    _set_slot(req, 0, gen=1)
    slots = torch.tensor([0], dtype=torch.int32, device=dev)
    gens = torch.tensor([1], dtype=torch.int64, device=dev)
    live = torch.tensor([1], dtype=torch.int32, device=dev)
    logits = torch.full((1, vocab), -30.0, dtype=torch.bfloat16, device=dev)

    @torch.compile(fullgraph=True)
    def compiled_step(buf: torch.Tensor) -> torch.Tensor:
        return apply_bpe_shadow_guard_slots(buf, guard, req, slots, gens, live)

    # Warmup outside capture.
    logits[0, 100], logits[0, 50] = 0.0, -2.75
    compiled_step(logits)
    torch.cuda.synchronize(dev)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled_step(logits)

    for lp_val, expect_fire in ((-2.75, True), (-1.125, False), (-2.5, True), (-4.5, False)):
        logits.fill_(-30.0)
        logits[0, 100], logits[0, 50] = 0.0, lp_val
        graph.replay()
        torch.cuda.synchronize(dev)
        fired = float(logits[0, 50].float().item()) < lp_val - 7.5
        assert fired == expect_fire

    # Also verify CUDA Graph replay with explicitly NaN-poisoned scratch between steps.
    sc = BpeShadowGuardScratch.allocate(1, dev)
    graph_sc = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph_sc):
        apply_bpe_shadow_guard_slots(logits, guard, req, slots, gens, live, scratch=sc)

    for lp_val, expect_fire in ((-2.75, True), (-1.125, False), (-2.5, True), (-4.5, False)):
        sc.part_r.fill_(float("nan"))
        sc.part_h_lo.fill_(float("nan"))
        sc.part_hp_lo.fill_(float("nan"))
        sc.m_val.fill_(float("nan"))
        sc.lp.fill_(float("nan"))
        sc.lp_post.fill_(float("nan"))
        sc.top_p.fill_(float("nan"))
        sc.p_tid.fill_(50)
        logits.fill_(-30.0)
        logits[0, 100], logits[0, 50] = 0.0, lp_val
        graph_sc.replay()
        torch.cuda.synchronize(dev)
        fired = float(logits[0, 50].float().item()) < lp_val - 7.5
        assert fired == expect_fire


def _make_fake_requests(capacity: int, vocab_size: int, device: str | torch.device) -> DeviceRequestState:
    req = DeviceRequestState.allocate(torch.device(device), vocab_size=vocab_size, capacity=capacity)
    for s in range(capacity):
        _set_slot(req, s)
    return req


def _run_async_grammar_gating_suite(device: torch.device, *, vocab: int = 256) -> None:
    """Async grammar delivery (grammar_enabled=0, row_mask_index>=0) leaves constrained rows bit-exact untouched."""
    guard = BpeShadowGuardWeights.from_pairs([(100, 50)], device, vocab_size=vocab, persistent=False)
    guard_cpu = BpeShadowGuardWeights.from_pairs([(100, 50)], "cpu", vocab_size=vocab, persistent=False)

    # 1. Slots mode: 4 live unconstrained requests (grammar_enabled == 0), rows 0 & 2 constrained via async row_mask_index.
    req = _make_fake_requests(4, vocab, device)
    slots = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=device)
    gens = torch.ones((4,), dtype=torch.int64, device=device)
    live = torch.tensor([4], dtype=torch.int32, device=device)
    gd_slots = SimpleNamespace(
        row_mask_index=torch.tensor([0, -1, 1, -1], dtype=torch.int32, device=device),
        max_packed_rows=4,
    )

    logits_slots = torch.full((4, vocab), -30.0, dtype=torch.bfloat16, device=device)
    logits_slots[:, 100] = 0.0
    logits_slots[:, 50] = -2.5
    orig_slots = logits_slots.clone()
    ref_slots = apply_bpe_shadow_guard_cpu_ref(
        orig_slots.cpu().clone(),
        guard_cpu,
        active_mask=[True, True, True, True],
        slot_indices=[0, 1, 2, 3],
        requests=_make_fake_requests(4, vocab, "cpu"),
        async_row_mask_index=[0, -1, 1, -1],
    )
    apply_bpe_shadow_guard_slots(logits_slots, guard, req, slots, gens, live, grammar_delivery=gd_slots)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    _assert_bit_exact(logits_slots, ref_slots, "async_grammar_slots")
    _assert_bit_exact(logits_slots[0], orig_slots[0], "async_grammar_slots_row0")
    _assert_bit_exact(logits_slots[2], orig_slots[2], "async_grammar_slots_row2")
    assert float(logits_slots[1, 50].float().item()) < -10.0
    assert float(logits_slots[3, 50].float().item()) < -10.0

    # 2. Dense verify with row_offsets: batch=2, width=3, lengths=[2, 3], row_offsets=[0, 2].
    # Packed rows: req0 -> [0, 1], req1 -> [2, 3, 4]. Constrain packed rows 0 and 3.
    req_v = _make_fake_requests(2, vocab, device)
    slots_v = torch.tensor([0, 1], dtype=torch.int32, device=device)
    gens_v = torch.ones((2,), dtype=torch.int64, device=device)
    live_v = torch.tensor([2], dtype=torch.int32, device=device)
    lengths = torch.tensor([2, 3], dtype=torch.int32, device=device)
    row_offsets = torch.tensor([0, 2], dtype=torch.int32, device=device)
    gd_verify = SimpleNamespace(
        row_mask_index=torch.tensor([0, -1, -1, 2, -1], dtype=torch.int32, device=device),
        max_packed_rows=5,
    )

    logits_dense = torch.full((2, 3, vocab), -30.0, dtype=torch.bfloat16, device=device)
    logits_dense[:, :, 100] = 0.0
    logits_dense[:, :, 50] = -2.5
    orig_dense = logits_dense.clone()
    apply_bpe_shadow_guard_verify(
        logits_dense,
        guard,
        req_v,
        slots_v,
        gens_v,
        live_v,
        batch=2,
        width=3,
        lengths=lengths,
        compact=False,
        grammar_delivery=gd_verify,
        row_offsets=row_offsets,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    _assert_bit_exact(logits_dense[0, 0], orig_dense[0, 0], "dense_verify_r0c0_constrained")
    assert float(logits_dense[0, 1, 50].float().item()) < -10.0
    _assert_bit_exact(logits_dense[0, 2], orig_dense[0, 2], "dense_verify_r0c2_inactive")
    assert float(logits_dense[1, 0, 50].float().item()) < -10.0
    _assert_bit_exact(logits_dense[1, 1], orig_dense[1, 1], "dense_verify_r1c1_constrained")
    assert float(logits_dense[1, 2, 50].float().item()) < -10.0

    # 3. Compact verify: 5 packed tokens + 1 padding token (pos=-1), packed rows 0 & 3 constrained.
    logits_compact = torch.full((6, vocab), -30.0, dtype=torch.bfloat16, device=device)
    logits_compact[:, 100] = 0.0
    logits_compact[:, 50] = -2.5
    orig_compact = logits_compact.clone()
    tok_req = torch.tensor([0, 0, 1, 1, 1, 0], dtype=torch.int32, device=device)
    tok_pos = torch.tensor([10, 11, 20, 21, 22, -1], dtype=torch.int64, device=device)
    apply_bpe_shadow_guard_verify(
        logits_compact,
        guard,
        req_v,
        slots_v,
        gens_v,
        live_v,
        batch=2,
        width=3,
        lengths=lengths,
        compact=True,
        token_requests=tok_req,
        token_positions=tok_pos,
        grammar_delivery=gd_verify,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    for r, expect_fire in ((0, False), (1, True), (2, True), (3, False), (4, True), (5, False)):
        if expect_fire:
            assert float(logits_compact[r, 50].float().item()) < -10.0
        else:
            _assert_bit_exact(logits_compact[r], orig_compact[r], f"compact_verify_row{r}")


def test_bpe_shadow_guard_validates_row_metadata_and_cpu_ref_layout() -> None:
    vocab = 128
    guard = BpeShadowGuardWeights.from_pairs([(20, 10)], "cpu", vocab_size=vocab, persistent=False)
    req = _make_fake_requests(2, vocab, "cpu")
    logits = torch.zeros((2, vocab), dtype=torch.bfloat16)
    slots = torch.tensor([0, 1], dtype=torch.int32)
    gens = torch.ones((2,), dtype=torch.int64)
    live = torch.tensor([2], dtype=torch.int32)

    # Short row_slot_ids rejected in slots mode.
    with pytest.raises(ValueError, match="row_slot_ids"):
        apply_bpe_shadow_guard_slots(logits, guard, req, slots[:1], gens, live)

    # Non-contiguous sample_enabled rejected.
    se_nc = torch.ones((4,), dtype=torch.int32)[::2]
    with pytest.raises(ValueError, match="sample_enabled"):
        apply_bpe_shadow_guard_slots(logits, guard, req, slots, gens, live, sample_enabled=se_nc)

    # Non-unit inner stride on requests.parameters rejected.
    bad_req = _make_fake_requests(2, vocab, "cpu")
    bad_req.parameters = bad_req.parameters.t().contiguous().t()
    with pytest.raises(ValueError, match="requests.parameters"):
        apply_bpe_shadow_guard_slots(logits, guard, bad_req, slots, gens, live)

    # Short grammar_delivery.row_mask_index rejected.
    bad_gd = SimpleNamespace(row_mask_index=torch.full((1,), -1, dtype=torch.int32), max_packed_rows=1)
    with pytest.raises(ValueError, match="max_packed_rows"):
        apply_bpe_shadow_guard_slots(logits, guard, req, slots, gens, live, grammar_delivery=bad_gd)

    # Verify rejects short lengths and non-contiguous token_requests.
    with pytest.raises(ValueError, match="lengths"):
        apply_bpe_shadow_guard_verify(
            torch.zeros((2, 2, vocab), dtype=torch.bfloat16),
            guard,
            req,
            slots,
            gens,
            live,
            batch=2,
            width=2,
            lengths=torch.tensor([1], dtype=torch.int32),
        )
    with pytest.raises(ValueError, match="token_requests"):
        apply_bpe_shadow_guard_verify(
            torch.zeros((2, vocab), dtype=torch.bfloat16),
            guard,
            req,
            slots,
            gens,
            live,
            batch=2,
            width=1,
            lengths=torch.tensor([1, 1], dtype=torch.int32),
            compact=True,
            token_requests=torch.tensor([0, 0, 1, 1], dtype=torch.int32)[::2],
            token_positions=torch.tensor([0, 0], dtype=torch.int64),
        )

    # CPU reference enforces same dtype and unit inner stride checks as Triton entrypoints.
    with pytest.raises(ValueError, match="BF16 or FP32"):
        apply_bpe_shadow_guard_cpu_ref(
            torch.zeros((2, vocab), dtype=torch.float16),
            guard,
            active_mask=[True, True],
            slot_indices=[0, 1],
            requests=req,
        )
    with pytest.raises(ValueError, match="unit inner stride"):
        apply_bpe_shadow_guard_cpu_ref(
            torch.zeros((vocab, 2), dtype=torch.float32).t(),
            guard,
            active_mask=[True, True],
            slot_indices=[0, 1],
            requests=req,
        )


@pytest.mark.skipif(not _RUN_CUDA, reason="set FLARE_RUN_CUDA_TESTS=1 with CUDA available")
def test_bpe_shadow_guard_cuda_async_grammar_gating() -> None:
    """Real CUDA Triton kernels skip rows constrained via async grammar_delivery.row_mask_index."""
    _run_async_grammar_gating_suite(torch.device("cuda", 0), vocab=4096)
