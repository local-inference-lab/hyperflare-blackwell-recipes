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
    apply_bpe_shadow_guard_cpu_ref,
    apply_bpe_shadow_guard_slots,
    apply_bpe_shadow_guard_verify,
    discover_bpe_shadow_pairs,
    validate_shadow_pairs,
)
from hyperflare_recipes.parameters import BpeShadowGuardParameters
from hyperflare_recipes.recipes.deepseek4.recipe import DeepSeek4Parameters
from hyperflare_recipes.recipes.kimi3.recipe import Kimi3Parameters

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


def test_discover_tiktoken_same_script_incomplete_bridge_only(tmp_path: Path) -> None:
    # Base 256 byte tokens plus targeted multi-byte tokens and bridges:
    #   - Hangul ' 무' (20 eb ac b4) with prefix ' \xeb\xac' (20 eb ac) and incomplete bridge b4 eb
    #   - Hangul '무'  (eb ac b4)    with prefix '\xeb\xac'  (eb ac)    and incomplete bridge b4 eb
    #   - Hangul '되'  (eb 90 98)    with complete-tail bridge 98 eb 8b a4 (must be EXCLUDED!)
    #   - Greek  'δ'   (ce b4)       ending in b4 (cross-script vs Hangul b4 eb -> must be EXCLUDED!)
    #   - Bengali digit '৯' (e0 a7 af) with incomplete bridge af e0 a6 (digit, not letter -> EXCLUDED!)
    entries: list[tuple[bytes, int]] = [(bytes([b]), b) for b in range(256)]
    extra = [
        (b"\xb4\xeb", 300),                    # incomplete-tail Hangul bridge (b4 + lead eb)
        (b"\x98\xeb\x8b\xa4", 301),            # complete-tail bridge (98 + '다'), must NOT trigger
        (b"\xaf\xe0\xa6", 302),                # incomplete-tail Bengali bridge
        (b"\xeb\xac", 310),                    # P('무')
        (b" \xeb\xac", 311),                   # P(' 무')
        (b"\xeb\x90", 312),                    # P('되')
        (b"\xe0\xa7", 313),                    # P('৯')
        ("무".encode("utf-8"), 400),           # M1 -> P=310 via B=300
        (" 무".encode("utf-8"), 401),          # M2 -> P=311 via B=300
        ("되".encode("utf-8"), 402),           # complete-tail bridge only -> excluded
        ("δ".encode("utf-8"), 403),            # Greek ending in 0xb4 -> cross-script -> excluded
        ("৯".encode("utf-8"), 404),            # Bengali digit -> non-letter -> excluded
    ]
    entries.extend(extra)
    lines = [f"{base64.b64encode(raw).decode('ascii')} {tid}" for raw, tid in entries]
    (tmp_path / "tiktoken.model").write_text("\n".join(lines) + "\n", encoding="utf-8")

    pairs, fmt, digest = discover_bpe_shadow_pairs(tmp_path, vocab_size=512)
    assert fmt == "tiktoken"
    assert len(digest) == 64
    assert pairs == [(400, 310), (401, 311)]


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
        BpeShadowGuardParameters(enabled=True, top_p_ref=1.0)
    with pytest.raises(ValueError):
        BpeShadowGuardParameters(enabled=True, penalty=float("nan"))

    # Enabled field must carry TARGET_WEIGHT scope so --reuse-weights never mixes guarded/unguarded cores.
    field_meta = BpeShadowGuardParameters.__dataclass_fields__["enabled"].metadata
    assert field_meta["ignition_param_spec"].scope is ParameterScope.TARGET_WEIGHT

    # Both Kimi3Parameters and DeepSeek4Parameters expose bpe_shadow_guard disabled by default.
    assert Kimi3Parameters().bpe_shadow_guard.enabled is False
    assert DeepSeek4Parameters().bpe_shadow_guard.enabled is False


def _run_kernel_parity_suite(device: torch.device, *, vocab_size: int = 4096) -> None:
    """Exercise slots, dense verify, and compact verify kernels bit-exact against CPU FP32 ref."""
    # Pairs include two M tokens sharing P=50 (testing both dominant and tied shared-P cases).
    pairs = [(100, 50), (120, 50), (200, 60)]
    guard = BpeShadowGuardWeights.from_pairs(
        pairs,
        device,
        vocab_size=vocab_size,
        penalty=-8.0,
        gap_min=1.25,
        max_tail_r=0.25,
        top_p_ref=0.95,
        persistent=False,
    )

    for dtype in (torch.bfloat16, torch.float32):
        # 18 rows covering positives, boundaries, deadzone, ties, post-eviction guard, tail cap, NaN, and neutral gates.
        nrows = 18
        req = DeviceRequestState.allocate(device, vocab_size=vocab_size, capacity=nrows)
        for s in range(nrows):
            _set_slot(req, s, gen=10 + s)

        # Configure non-neutral / inactive rows 11..17:
        _set_slot(req, 11, gen=21, grammar=1)                    # grammar enabled -> NO FIRE
        _set_slot(req, 12, gen=22, temp=0.8)                     # temp != 1.0 -> NO FIRE
        _set_slot(req, 13, gen=23, top_p=0.90)                   # top_p != 0.95 -> NO FIRE
        _set_slot(req, 14, gen=24, min_p=0.05)                   # min_p != 0.0 -> NO FIRE
        _set_slot(req, 15, gen=25, top_k=50)                     # 0 < top_k < vocab -> NO FIRE
        _set_slot(req, 16, gen=26, rep=1.1)                      # rep_pen != 1.0 -> NO FIRE
        _set_slot(req, 17, gen=27, status=FINISHED)              # FINISHED -> NO FIRE

        base = torch.full((nrows, vocab_size), -30.0, dtype=dtype, device=device)
        # r0: canonical FIRE (gap=2.75, small tail)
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
        for r in range(11, nrows):
            base[r, 200], base[r, 60] = 0.0, -2.75

        slot_ids = torch.arange(nrows, dtype=torch.int32, device=device)
        row_gens = torch.tensor([10 + r for r in range(nrows)], dtype=torch.int64, device=device)
        live = torch.tensor([nrows], dtype=torch.int32, device=device)
        sample_en = torch.ones((nrows,), dtype=torch.int32, device=device)
        sample_en[16] = 1  # already blocked by rep_pen

        # Poison scratch with NaN / -1 to prove zero stale-scratch dependence.
        sc = BpeShadowGuardScratch.allocate(nrows, device)
        sc.part_r.fill_(float("nan"))
        sc.part_h_lo.fill_(float("nan"))
        sc.part_hp_lo.fill_(float("nan"))
        sc.invalid.fill_(0)
        sc.p_tid.fill_(50)

        out_triton = base.clone()
        apply_bpe_shadow_guard_slots(
            out_triton, guard, req, slot_ids, row_gens, live, sample_enabled=sample_en, scratch=sc,
        )
        out_ref = base.clone()
        apply_bpe_shadow_guard_cpu_ref(
            out_ref,
            guard,
            active_mask=[True] * nrows,
            slot_indices=list(range(nrows)),
            requests=req,
        )
        for r in range(nrows):
            _assert_bit_exact(out_triton[r], out_ref[r], f"slots-{dtype}-r{r}")

        # Explicitly verify expected fire set {0, 1, 3, 4} and strict no-op on every other row.
        for r in (0, 1, 3, 4):
            assert float(out_triton[r, 50].float().item()) < float(base[r, 50].float().item()) - 7.5, f"r{r} did not fire"
        for r in (2, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17):
            _assert_bit_exact(out_triton[r], base[r], f"slots-noop-{dtype}-r{r}")

        # Verify dense (b=2, w=3) and compact (packed=4) layouts.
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
    """Run all three Triton kernels under TRITON_INTERPRET=1 in a clean subprocess for bit-exact CPU parity."""
    code = (
        "import torch\n"
        "from tests.components.test_bpe_shadow_guard import _run_kernel_parity_suite\n"
        "_run_kernel_parity_suite(torch.device('cpu'), vocab_size=4096)\n"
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
def test_cuda_parity_and_graph_replay() -> None:
    dev = torch.device("cuda", 0)
    _run_kernel_parity_suite(dev, vocab_size=4096)

    # CUDA Graph capture + multi-step replay with NaN-poisoned scratch between steps.
    vocab = 4096
    guard = BpeShadowGuardWeights.from_pairs([(100, 50)], dev, vocab_size=vocab, persistent=False)
    req = DeviceRequestState.allocate(dev, vocab_size=vocab, capacity=1)
    _set_slot(req, 0, gen=1)
    slots = torch.tensor([0], dtype=torch.int32, device=dev)
    gens = torch.tensor([1], dtype=torch.int64, device=dev)
    live = torch.tensor([1], dtype=torch.int32, device=dev)
    logits = torch.full((1, vocab), -30.0, dtype=torch.bfloat16, device=dev)
    sc = BpeShadowGuardScratch.allocate(1, dev)

    # Warmup then capture.
    logits[0, 100], logits[0, 50] = 0.0, -2.75
    apply_bpe_shadow_guard_slots(logits, guard, req, slots, gens, live, scratch=sc)
    torch.cuda.synchronize(dev)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        apply_bpe_shadow_guard_slots(logits, guard, req, slots, gens, live, scratch=sc)

    for lp_val, expect_fire in ((-2.75, True), (-1.125, False), (-2.5, True), (-4.5, False)):
        sc.part_r.fill_(float("nan"))
        sc.part_h_lo.fill_(float("nan"))
        sc.part_hp_lo.fill_(float("nan"))
        logits.fill_(-30.0)
        logits[0, 100], logits[0, 50] = 0.0, lp_val
        graph.replay()
        torch.cuda.synchronize(dev)
        fired = float(logits[0, 50].float().item()) < lp_val - 7.5
        assert fired == expect_fire
