# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contract, AST, real-catalog, CPU reference, and CUDA-graph toggle tests for `sampling_grammar_enabled`."""

from __future__ import annotations

import ast
import importlib
import os
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ignition.components.sampling import DeviceRequestState, RequestAdmission
from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.execution import GraphSignature

from hyperflare_recipes.components.mixed_batch import (
    mixed_forward_inputs,
    non_mixed_forward_inputs,
)
from hyperflare_recipes.components.sampling_grammar import (
    SAMPLING_GRAMMAR_ENABLED_BUFFER,
    SAMPLING_GRAMMAR_GRAPH_KINDS,
    SAMPLING_GRAMMAR_INPUTS,
    SAMPLING_GRAMMAR_MASK_BUFFER,
    bind_sampling_grammar_contract,
)
from hyperflare_recipes.components.steering import TEXT_FORWARD_GRAPH_KINDS


def _discover_recipe_packages() -> tuple[str, ...]:
    root = Path(__file__).resolve().parents[2] / "hyperflare_recipes" / "recipes"
    return tuple(sorted(p.parent.name for p in root.glob("*/contract.py")))


ALL_RECIPES = _discover_recipe_packages()

HELIOS_SAMPLING_KINDS = frozenset({
    p.PREFILL,
    p.TERMINAL_PREFILL,
    p.SCORED_PREFILL,
    p.DECODE,
    p.SPECULATIVE,
    p.MIXED,
    p.RESUME,
})

requires_cuda = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and CUDA GPU",
)


def _helios_sampling_graphs_bind_grammar_enabled(model_contract: dict) -> bool:
    """Exact Python mirror of Helios `sampling_graphs_bind_grammar_enabled(config)`."""
    saw_sampling = False
    for graph in model_contract["graphs"]:
        if graph["kind"] in HELIOS_SAMPLING_KINDS:
            saw_sampling = True
            if not any(
                binding["source"] == p.GRAMMAR_ENABLED
                and binding["buffer"] == SAMPLING_GRAMMAR_ENABLED_BUFFER
                and binding["indexing"] == p.REQUEST_ROW
                for binding in graph["inputs"]
            ):
                return False
    return saw_sampling


def test_sampling_grammar_helper_contract_and_mixed_batch_inputs():
    """Shared helper binds all 7 sampling kinds only, preserves idempotency, and pairs mask+enabled."""
    all_kinds = (
        "prefill",
        "terminal_prefill",
        "scored_prefill",
        "decode",
        "speculative",
        "mixed",
        "resume",
        "init",
        "restore",
        "snapshot",
    )
    inputs = {kind: c.text_inputs(kind) for kind in all_kinds}
    inputs["vision"] = {}
    assert SAMPLING_GRAMMAR_GRAPH_KINDS is TEXT_FORWARD_GRAPH_KINDS
    assert bind_sampling_grammar_contract(inputs) is None
    # Idempotency check.
    assert bind_sampling_grammar_contract(inputs) is None

    binding_ids = set()
    for kind in SAMPLING_GRAMMAR_GRAPH_KINDS:
        binding = inputs[kind][SAMPLING_GRAMMAR_ENABLED_BUFFER]
        binding_ids.add(id(binding))
        assert binding["buffer"] == SAMPLING_GRAMMAR_ENABLED_BUFFER
        assert binding["source"] == p.GRAMMAR_ENABLED
        assert binding["indexing"] == p.REQUEST_ROW
    assert len(binding_ids) == len(SAMPLING_GRAMMAR_GRAPH_KINDS), "each kind must receive a fresh binding dict"

    for non_sampling in ("init", "restore", "snapshot", "vision"):
        assert SAMPLING_GRAMMAR_ENABLED_BUFFER not in inputs[non_sampling]

    for admission_kind in ("init", "restore"):
        adm = inputs[admission_kind]["admission_grammar_enabled"]
        assert adm["source"] == p.GRAMMAR_ENABLED
        assert adm["indexing"] == p.ACTIVE_ROW

    fake_in = SimpleNamespace(buffers=lambda: ("row_slot_ids", "prefill_row"))
    assert SAMPLING_GRAMMAR_ENABLED_BUFFER in non_mixed_forward_inputs(fake_in)
    assert SAMPLING_GRAMMAR_MASK_BUFFER in non_mixed_forward_inputs(fake_in)
    assert SAMPLING_GRAMMAR_ENABLED_BUFFER in mixed_forward_inputs(fake_in)
    assert SAMPLING_GRAMMAR_MASK_BUFFER in mixed_forward_inputs(fake_in)


def test_discovered_recipes_cover_all_registered_official_recipes():
    """Every official recipe in `hyperflare_recipes.recipes.recipes()` must map to a tested package."""
    from hyperflare_recipes.recipes import recipes

    root = Path(__file__).resolve().parents[2] / "hyperflare_recipes" / "recipes"
    all_contract_pkgs = {p.parent.name for p in root.glob("*/contract.py")}
    all_bootstrap_pkgs = {p.parent.name for p in root.glob("*/bootstrap.py")}
    assert set(ALL_RECIPES) == all_contract_pkgs == all_bootstrap_pkgs
    assert len(ALL_RECIPES) >= 23
    for recipe in recipes():
        prepare_mod = recipe.prepare.__module__
        parts = prepare_mod.split(".")
        assert parts[:2] == ["hyperflare_recipes", "recipes"], f"unexpected recipe module {prepare_mod}"
        pkg = parts[2]
        if pkg in ALL_RECIPES:
            continue
        # Delegating wrapper packages (such as kimi31 -> kimi3) must import a covered package's bootstrap.
        wrapper_path = root / pkg / "recipe.py"
        wrapper_src = wrapper_path.read_text()
        delegated = [
            target
            for target in ALL_RECIPES
            if f"recipes.{target}." in wrapper_src or f"from ..{target}" in wrapper_src
        ]
        assert delegated, (
            f"official recipe {recipe.name!r} ({prepare_mod}) neither owns a contract.py in ALL_RECIPES "
            f"nor delegates to one in {wrapper_path}"
        )


def _str_constants(node: ast.AST) -> set[str]:
    return {
        sub.value
        for sub in ast.walk(node)
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str)
    }


@pytest.mark.parametrize("recipe", ALL_RECIPES)
def test_recipe_bootstrap_ast_wires_sampling_grammar_enabled_everywhere(recipe):
    """AST-verify every recipe bootstrap registers `requests.grammar_enabled` and pairs every mask tuple."""
    root = Path(__file__).resolve().parents[2]
    bootstrap_path = root / "hyperflare_recipes" / "recipes" / recipe / "bootstrap.py"
    tree = ast.parse(bootstrap_path.read_text(), filename=str(bootstrap_path))

    # 1. Verify EVERY buffer registration site binding `sampling_grammar_mask` also
    #    binds `sampling_grammar_enabled` to `*.grammar_enabled` (guards multi-path bootstraps
    #    such as deepseek41's `_assemble_reference_prepared_model` + `prepare_rank`).
    mask_buffer_sites = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            kw_map = {kw.arg: kw.value for kw in node.keywords if kw.arg is not None}
            if SAMPLING_GRAMMAR_MASK_BUFFER in kw_map:
                mask_buffer_sites += 1
                en_val = kw_map.get(SAMPLING_GRAMMAR_ENABLED_BUFFER)
                assert isinstance(en_val, ast.Attribute) and en_val.attr == "grammar_enabled", (
                    f"{recipe}/bootstrap.py:{node.lineno} registers sampling_grammar_mask "
                    "without sampling_grammar_enabled=requests.grammar_enabled"
                )
        if isinstance(node, ast.Dict):
            dict_map = {
                k.value: v
                for k, v in zip(node.keys, node.values)
                if isinstance(k, ast.Constant) and isinstance(k.value, str)
            }
            if SAMPLING_GRAMMAR_MASK_BUFFER in dict_map:
                mask_buffer_sites += 1
                en_val = dict_map.get(SAMPLING_GRAMMAR_ENABLED_BUFFER)
                assert isinstance(en_val, ast.Attribute) and en_val.attr == "grammar_enabled", (
                    f"{recipe}/bootstrap.py:{node.lineno} dict registers sampling_grammar_mask "
                    "without sampling_grammar_enabled: requests.grammar_enabled"
                )
    assert mask_buffer_sites >= 1, (
        f"{recipe}/bootstrap.py must register sampling_grammar_mask + sampling_grammar_enabled"
    )
    if recipe == "deepseek41":
        assert mask_buffer_sites >= 2, (
            "deepseek41/bootstrap.py must bind sampling_grammar_enabled in both reference and rank assembly"
        )

    # 2. Verify every AST Tuple/List containing "sampling_grammar_mask" also contains
    #    "sampling_grammar_enabled", and every bootstrap uses `*SAMPLING_GRAMMAR_INPUTS` or paired literals.
    saw_input_tuple = False
    for node in ast.walk(tree):
        if isinstance(node, (ast.Tuple, ast.List)):
            direct_strs = {
                elt.value
                for elt in node.elts
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
            }
            starred_names = {
                elt.value.id
                for elt in node.elts
                if isinstance(elt, ast.Starred) and isinstance(elt.value, ast.Name)
            }
            if "SAMPLING_GRAMMAR_INPUTS" in starred_names:
                saw_input_tuple = True
            if SAMPLING_GRAMMAR_MASK_BUFFER in direct_strs:
                saw_input_tuple = True
                assert SAMPLING_GRAMMAR_ENABLED_BUFFER in direct_strs, (
                    f"{recipe}/bootstrap.py:{node.lineno} tuple lists sampling_grammar_mask "
                    "without sampling_grammar_enabled"
                )
        # 3. Verify no `packed_inputs` comprehension filters out `sampling_grammar_enabled`.
        if isinstance(node, ast.Assign):
            names = {t.id for t in node.targets if isinstance(t, ast.Name)}
            if "packed_inputs" in names:
                assert SAMPLING_GRAMMAR_ENABLED_BUFFER not in _str_constants(node.value), (
                    f"{recipe}/bootstrap.py:{node.lineno} packed_inputs must not filter out sampling_grammar_enabled"
                )
    assert saw_input_tuple, (
        f"{recipe}/bootstrap.py expected at least one *SAMPLING_GRAMMAR_INPUTS or paired grammar tuple"
    )


def test_real_catalog_builders_emit_sampling_grammar_enabled_for_helios(monkeypatch):
    """Verify real CPU-runnable catalog builders emit `sampling_grammar_enabled` through `contract.prepare`."""
    import hyperflare_recipes.components.parallel_draft as parallel_draft
    from hyperflare_recipes.recipes.inkling2_parallax import contract as parallax_contract
    from hyperflare_recipes.recipes.inkling2_parallax.bootstrap import (
        FORWARD_INPUT_FIELDS,
        RESUME_INPUT_FIELDS,
        ParallaxPreparationConfig,
        build_parallax_graph_signatures,
    )
    from hyperflare_recipes.recipes.kimi3 import contract as kimi3_contract
    from hyperflare_recipes.recipes.kimi3.bootstrap import _register_speculative_graphs
    from hyperflare_recipes.recipes.kimi3.config import DSparkConfig
    from hyperflare_recipes.recipes.kimi3.dspark import DraftForwards

    # 1. inkling2_parallax real full-catalog builder (prefill, terminal_prefill, decode, speculative,
    #    packed-speculative, resume, init, restore, snapshot) -> real contract.prepare().
    assert SAMPLING_GRAMMAR_ENABLED_BUFFER in FORWARD_INPUT_FIELDS
    assert SAMPLING_GRAMMAR_ENABLED_BUFFER in RESUME_INPUT_FIELDS
    signatures = build_parallax_graph_signatures(ParallaxPreparationConfig())
    fake_pool = SimpleNamespace(
        layout=SimpleNamespace(
            row_bytes=256,
            region=lambda _name: SimpleNamespace(offset=0, nbytes=8),
        ),
        pages={},
    )
    buffers = {
        "page_tables": torch.zeros((4, 16), dtype=torch.int32),
        "state_pool": torch.zeros((8, 256), dtype=torch.uint8),
        "request_pending_token": torch.zeros((4,), dtype=torch.int64),
        "sampling_grammar_mask": torch.zeros((4, 32), dtype=torch.int32),
        "sampling_grammar_enabled": torch.zeros((4,), dtype=torch.int32),
    }
    parallax_doc = parallax_contract.prepare(signatures, buffers, fake_pool, vocabulary=1024)
    assert _helios_sampling_graphs_bind_grammar_enabled(parallax_doc)
    for graph in parallax_doc["graphs"]:
        bound = [b for b in graph["inputs"] if b["buffer"] == SAMPLING_GRAMMAR_ENABLED_BUFFER]
        adm = [b for b in graph["inputs"] if b["buffer"] == "admission_grammar_enabled"]
        if graph["kind"] in HELIOS_SAMPLING_KINDS:
            assert len(bound) == 1 and bound[0]["source"] == p.GRAMMAR_ENABLED
            assert adm == []
        elif graph["kind"] in (p.INIT, p.RESTORE):
            assert bound == []
            assert len(adm) == 1 and adm[0]["source"] == p.GRAMMAR_ENABLED and adm[0]["indexing"] == p.ACTIVE_ROW
        else:
            assert bound == [] and adm == []

    # 2. kimi3 real speculative graph registrar -> real kimi3 contract.prepare().
    recorded: dict[str, GraphSignature] = {}
    draft = DraftForwards(None, None, lambda gather_rows=None: torch.arange(7)[:gather_rows], None)
    owner = SimpleNamespace(
        forwards=draft,
        block_proposal_broadcast=False,
        weights=SimpleNamespace(config=SimpleNamespace(draft=DSparkConfig({})), bpe_shadow_guard=None),
    )

    class _StubRound:
        def __init__(self, _owner, _batch, _width, _name, *, target_token_capacity, forwards, bpe_shadow_guard=None):
            self.target_token_capacity = target_token_capacity
            self.forwards = forwards
            self.bpe_shadow_guard = bpe_shadow_guard

        def prepare(self):
            return None

    monkeypatch.setattr(parallel_draft, "PreparedParallelDraftRound", _StubRound)

    def _reg(name, _op, kind, rows, tokens, fields, *, enabled, packed_tokens):
        recorded[name] = GraphSignature(
            kind, rows, tokens, fields, speculation_enabled=enabled, packed_token_capacity=packed_tokens
        )

    _register_speculative_graphs(
        owner,
        [(1, 4, 4), (2, 4, 6)],
        SimpleNamespace(buffers=lambda: ("row_slot_ids", "query_lengths")),
        _reg,
    )
    assert recorded
    for sig in recorded.values():
        assert SAMPLING_GRAMMAR_ENABLED_BUFFER in sig.inputs
        assert SAMPLING_GRAMMAR_MASK_BUFFER in sig.inputs
    kimi_doc = kimi3_contract.prepare(
        recorded, buffers, fake_pool, vocabulary=1024, page_tokens=64, draft_lag=1, vision=False
    )
    assert _helios_sampling_graphs_bind_grammar_enabled(kimi_doc)

    # 3. Real mixed_batch production input helpers -> real gemma4, qwen38_dense, nemotron_parse, & ovis_ocr3 contracts.
    from hyperflare_recipes.recipes.ergo.bootstrap import _forward_inputs as ergo_forward_inputs
    from hyperflare_recipes.recipes.ergo import contract as ergo_contract
    from hyperflare_recipes.recipes.gemma4 import contract as gemma4_contract
    from hyperflare_recipes.recipes.nemotron_parse import contract as nemotron_parse_contract
    from hyperflare_recipes.recipes.ovis_ocr3 import contract as ovis_ocr3_contract
    from hyperflare_recipes.recipes.qwen38_dense import contract as qwen38_dense_contract

    mb_inputs = SimpleNamespace(
        buffers=lambda: ("row_slot_ids", "query_lengths", "prefill_row"),
        steering_scales=None,
    )
    mb_non_mixed = non_mixed_forward_inputs(mb_inputs)
    mb_mixed = mixed_forward_inputs(mb_inputs)
    mb_sigs = {
        "prefill": GraphSignature("prefill", 1, 64, mb_non_mixed),
        "decode": GraphSignature("decode", 2, 1, mb_non_mixed),
        "mixed": GraphSignature(
            "mixed", 4, 1, mb_mixed, speculation_enabled=False, prefill_capacity=128
        ),
        "resume": GraphSignature(
            "resume", 2, 1, ("row_slot_ids", *SAMPLING_GRAMMAR_INPUTS)
        ),
        "init": GraphSignature("init", 2, 1, tuple(c.text_inputs("init").keys())),
        "restore": GraphSignature("restore", 2, 1, tuple(c.text_inputs("restore").keys())),
        "snapshot": GraphSignature("snapshot", 2, 1, ("row_slot_ids", "page_tables")),
    }
    mb_buffers = dict(buffers)
    mb_buffers["request_state_rows"] = torch.zeros((4,), dtype=torch.int32)
    mb_buffers["row_slot_ids"] = torch.zeros((4,), dtype=torch.int32)
    mb_buffers["query_lengths"] = torch.zeros((4,), dtype=torch.int32)
    mb_buffers["prefill_row"] = torch.zeros((4,), dtype=torch.int32)
    for mod, extra_kw in (
        (gemma4_contract, {"world_size": 1, "mtp": False}),
        (qwen38_dense_contract, {"image_slots": 0}),
        (nemotron_parse_contract, {"image_slots": 0, "mtp": False}),
        (ovis_ocr3_contract, {"image_slots": 0}),
    ):
        doc = mod.prepare(mb_sigs, mb_buffers, fake_pool, vocabulary=1024, **extra_kw)
        assert _helios_sampling_graphs_bind_grammar_enabled(doc)

    # 4. Real ergo._forward_inputs builder -> real ergo contract.prepare().
    ergo_fwd = ergo_forward_inputs(mb_inputs)
    ergo_resume = ergo_forward_inputs(mb_inputs, resume=True)
    assert SAMPLING_GRAMMAR_MASK_BUFFER in ergo_fwd and SAMPLING_GRAMMAR_ENABLED_BUFFER in ergo_fwd
    assert SAMPLING_GRAMMAR_MASK_BUFFER in ergo_resume and SAMPLING_GRAMMAR_ENABLED_BUFFER in ergo_resume
    ergo_sigs = {
        "prefill": GraphSignature("prefill", 1, 64, ergo_fwd),
        "decode": GraphSignature("decode", 2, 1, ergo_fwd),
        "resume": GraphSignature("resume", 2, 1, ergo_resume),
        "init": GraphSignature("init", 2, 1, tuple(c.text_inputs("init").keys())),
    }
    ergo_doc = ergo_contract.prepare(ergo_sigs, mb_buffers, fake_pool, vocabulary=1024)
    assert _helios_sampling_graphs_bind_grammar_enabled(ergo_doc)


@pytest.mark.parametrize("recipe", ALL_RECIPES)
def test_recipe_contract_binds_sampling_grammar_enabled_for_helios(recipe):
    """Every recipe contract emits `(sampling_grammar_enabled, GRAMMAR_ENABLED, REQUEST_ROW)` on all 7 sampling kinds."""
    module = importlib.import_module(f"hyperflare_recipes.recipes.{recipe}.contract")

    fake_pool = SimpleNamespace(
        layout=SimpleNamespace(
            row_bytes=256,
            region=lambda _name: SimpleNamespace(offset=0, nbytes=8),
        ),
        pages={},
        config=SimpleNamespace(text={"compress_ratios": [1] * 8}),
    )
    buffers = {
        "page_tables": torch.zeros((4, 16), dtype=torch.int32),
        "draft_page_tables": torch.zeros((4, 16), dtype=torch.int32),
        "state_pool": torch.zeros((8, 256), dtype=torch.uint8),
        "request_pending_token": torch.zeros((4,), dtype=torch.int64),
        "sampling_grammar_mask": torch.zeros((4, 32), dtype=torch.int32),
        "sampling_grammar_enabled": torch.zeros((4,), dtype=torch.int32),
    }

    kinds = (
        "prefill",
        "terminal_prefill",
        "scored_prefill",
        "decode",
        "speculative",
        "mixed",
        "resume",
        "init",
        "restore",
        "snapshot",
    )
    signatures = {}
    for kind in kinds:
        fields = list(c.text_inputs(kind))
        if kind in SAMPLING_GRAMMAR_GRAPH_KINDS and SAMPLING_GRAMMAR_ENABLED_BUFFER not in fields:
            fields.append(SAMPLING_GRAMMAR_ENABLED_BUFFER)
        signatures[f"{kind}_test"] = GraphSignature(
            kind,
            1 if "prefill" in kind else 4,
            128 if "prefill" in kind else (4 if kind in ("speculative", "mixed") else 1),
            tuple(fields),
            speculation_enabled=(kind in ("speculative", "mixed")),
            prefill_capacity=128 if kind == "mixed" else 0,
        )

    params = inspect.signature(module.prepare).parameters
    kwargs = {}
    defaults = {
        "page_tokens": module.dcp_page_tokens(1) if hasattr(module, "dcp_page_tokens") else getattr(module, "PAGE_TOKENS", 64),
        "draft_lag": 0,
        "rows": 1,
        "vocabulary": 1024,
        "mtp": True,
        "dspark": False,
        "audio_slots": 4,
        "image_slots": 0,
        "vision": False,
        "replicated": False,
        "embedding_tables": (),
        "regions": (),
        "world_size": 1,
    }
    for key, val in defaults.items():
        if key in params:
            kwargs[key] = val
    if "audio_slots" in params:
        signatures["audio_encode_test"] = GraphSignature(
            "audio_encode",
            1,
            1,
            ("audio_feature_slot",),
        )
    if "frontend" in params:
        kwargs["frontend"] = importlib.import_module(
            f"hyperflare_recipes.recipes.{recipe}.frontend"
        ).FRONTEND

    contract = module.prepare(signatures, buffers, fake_pool, **kwargs)
    assert _helios_sampling_graphs_bind_grammar_enabled(contract), (
        f"{recipe} contract failed Helios sampling_graphs_bind_grammar_enabled gate"
    )
    for graph in contract["graphs"]:
        bound = [b for b in graph["inputs"] if b["buffer"] == SAMPLING_GRAMMAR_ENABLED_BUFFER]
        adm = [b for b in graph["inputs"] if b["buffer"] == "admission_grammar_enabled"]
        if graph["kind"] in HELIOS_SAMPLING_KINDS:
            assert len(bound) == 1
            assert bound[0]["source"] == p.GRAMMAR_ENABLED
            assert bound[0]["indexing"] == p.REQUEST_ROW
            assert adm == []
        elif graph["kind"] in (p.INIT, p.RESTORE):
            assert bound == []
            assert len(adm) == 1
            assert adm[0]["source"] == p.GRAMMAR_ENABLED
            assert adm[0]["indexing"] == p.ACTIVE_ROW
        else:
            assert bound == []
            assert adm == []


def test_cpu_speculative_grammar_enabled_in_place_toggle_non_identity_slots():
    """Verify `DeviceRequestState.grammar_enabled[slots[row]]` toggles `W > 1` clamping & masking across non-identity slots."""
    from hyperflare_recipes.components.speculation import PreparedSpeculativeDistributions

    capacity, batch, width, vocab = 4, 2, 4, 64
    state = DeviceRequestState.allocate("cpu", vocab_size=vocab, capacity=capacity)
    for slot in range(capacity):
        state.admit(
            slot,
            RequestAdmission(
                generation=1,
                seed=42 + slot,
                temperature=1.0,
                top_p=1.0,
                min_p=0.0,
                repetition_penalty=1.0,
                presence_penalty=0.0,
                frequency_penalty=0.0,
                top_k=1,
                max_new_tokens=32,
                eos_token_ids=(),
            ),
            [1, 2, 3],
        )
    # Allow only token 7 in grammar_mask while raw logits peak at token 19.
    state.grammar_mask.zero_()
    state.grammar_mask[:, 0] = 1 << 7

    logits = torch.full((batch, width, vocab), -10.0, dtype=torch.float32)
    logits[:, :, 7] = 1.0
    logits[:, :, 19] = 5.0
    # Non-identity slot mapping: submission row 0 -> physical slot 3, submission row 1 -> physical slot 1.
    slots = torch.tensor([3, 1], dtype=torch.int32)
    gens = torch.tensor([1, 1], dtype=torch.int64)
    live = torch.tensor([batch], dtype=torch.int32)
    candidates = torch.tensor([[7, 7, 7], [7, 7, 7]], dtype=torch.int64)

    op = PreparedSpeculativeDistributions(logits, state, slots, gens, live, candidates)
    scratch = {
        "scores": torch.empty((batch, width, vocab), dtype=torch.float32),
        "maximum": torch.empty((batch, width), dtype=torch.float32),
        "valid": torch.empty((batch, width), dtype=torch.bool),
        "packed_top_k": torch.empty((batch * width,), dtype=torch.int32),
        "packed_top_p": torch.empty((batch * width,), dtype=torch.float32),
    }

    # Step 1: slots 0,2 disabled (decoy!) while active slots 3,1 enabled -> both rows clamped & masked!
    state.grammar_enabled.copy_(torch.tensor([0, 1, 0, 1], dtype=torch.int32))
    op._prepare_scores(scratch, logits)
    assert scratch["valid"].tolist() == [
        [True, False, False, False],
        [True, False, False, False],
    ]
    assert torch.isneginf(scratch["scores"][:, 0, 19]).all()
    assert torch.allclose(scratch["scores"][:, 0, 7], torch.ones(batch))

    # Step 2: Mixed batch - decoy slot 0 = 1, active slot 3 = 0 (row 0 unlocked W=4), active slot 1 = 1 (row 1 masked W=1).
    state.grammar_enabled.copy_(torch.tensor([1, 1, 1, 0], dtype=torch.int32))
    op._prepare_scores(scratch, logits)
    assert scratch["valid"].tolist() == [
        [True, True, True, True],
        [True, False, False, False],
    ]
    assert torch.allclose(scratch["scores"][0, :, 19], torch.full((width,), 5.0))
    assert torch.isneginf(scratch["scores"][1, 0, 19])

    # Step 3: Toggle active slot 3 back to 1 and active slot 1 to 0 (with decoy slot 0 = 0) -> exact inverse!
    state.grammar_enabled.copy_(torch.tensor([0, 0, 1, 1], dtype=torch.int32))
    op._prepare_scores(scratch, logits)
    assert scratch["valid"].tolist() == [
        [True, False, False, False],
        [True, True, True, True],
    ]
    assert torch.isneginf(scratch["scores"][0, 0, 19])
    assert torch.allclose(scratch["scores"][1, :, 19], torch.full((width,), 5.0))


@requires_cuda
@torch.no_grad()
def test_cuda_graph_per_step_grammar_enabled_toggle_vocabulary_topk_and_speculation():
    """CUDA-graph replay honors per-step `grammar_enabled[slots[row]]` flips across non-identity slots."""
    from hyperflare_recipes.components.speculation import PreparedSpeculativeDistributions
    from hyperflare_recipes.components.vocabulary_topk import (
        PreparedVocabularyTopKDistributions,
    )

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    capacity, batch, width, vocab, max_top_k = 4, 2, 4, 1024, 16

    state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=capacity)
    for slot in range(capacity):
        state.admit(
            slot,
            RequestAdmission(
                generation=3,
                seed=100 + slot,
                temperature=1.0,
                top_p=1.0,
                min_p=0.0,
                repetition_penalty=1.0,
                presence_penalty=0.0,
                frequency_penalty=0.0,
                top_k=1,
                max_new_tokens=64,
                eos_token_ids=(),
            ),
            [1, 2, 3],
        )
    # Allow only token 11 in grammar_mask while raw logits peak at token 29.
    state.grammar_mask.zero_()
    state.grammar_mask[:, 0] = 1 << 11

    logits = torch.full((batch, width, vocab), -10.0, dtype=torch.bfloat16, device=device)
    logits[:, :, 11] = 1.0
    logits[:, :, 29] = 6.0
    # Non-identity slot mapping: row 0 -> slot 3, row 1 -> slot 1 (slot 0 gets opposite decoy flag).
    slots = torch.tensor([3, 1], dtype=torch.int32, device=device)
    gens = torch.tensor([3, 3], dtype=torch.int64, device=device)
    live = torch.tensor([batch], dtype=torch.int32, device=device)
    candidates = torch.full((batch, width - 1), 11, dtype=torch.int64, device=device)

    topk_op = PreparedVocabularyTopKDistributions(
        logits,
        state,
        slots,
        gens,
        live,
        candidates,
        start=0,
        runtime=None,
        session=None,
        coordinator=None,
        name="topk.grammar_toggle",
        max_top_k=max_top_k,
    )
    topk_op.prepare()

    dense_op = PreparedSpeculativeDistributions(
        logits, state, slots, gens, live, candidates
    )
    dense_op.prepare()

    # Warmup before CUDA graph capture.
    state.grammar_enabled.copy_(torch.tensor([0, 1, 0, 1], dtype=torch.int32, device=device))
    topk_op()
    dense_op()
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        topk_ids, topk_probs, topk_valid = topk_op()
        dense_probs = dense_op()
    dense_valid = dense_op.valid

    # Replay 1: active slots [3, 1] both enabled (decoy slot 0 = 0) -> both rows masked (11) & clamped W=1.
    state.grammar_enabled.copy_(torch.tensor([0, 1, 0, 1], dtype=torch.int32, device=device))
    graph.replay()
    torch.cuda.synchronize()
    expected_11 = [[True, False, False, False], [True, False, False, False]]
    assert topk_valid.tolist() == expected_11
    assert dense_valid.tolist() == expected_11
    assert topk_ids[:, 0, 0].tolist() == [11, 11]
    assert dense_probs[:, 0].argmax(dim=-1).tolist() == [11, 11]

    # Replay 2: active slot 3 = 0 (row 0 unlocked W=4, token 29), active slot 1 = 1 (row 1 masked W=1, token 11), decoy slot 0 = 1.
    state.grammar_enabled.copy_(torch.tensor([1, 1, 1, 0], dtype=torch.int32, device=device))
    graph.replay()
    torch.cuda.synchronize()
    expected_01 = [[True, True, True, True], [True, False, False, False]]
    assert topk_valid.tolist() == expected_01
    assert dense_valid.tolist() == expected_01
    assert topk_ids[0, :, 0].tolist() == [29, 29, 29, 29]
    assert topk_ids[1, 0, 0].item() == 11
    assert dense_probs[0].argmax(dim=-1).tolist() == [29, 29, 29, 29]
    assert dense_probs[1, 0].argmax(dim=-1).item() == 11

    # Replay 3: active slot 3 = 1 (row 0 masked W=1, token 11), active slot 1 = 0 (row 1 unlocked W=4, token 29), decoy slot 0 = 0.
    state.grammar_enabled.copy_(torch.tensor([0, 0, 1, 1], dtype=torch.int32, device=device))
    graph.replay()
    torch.cuda.synchronize()
    expected_10 = [[True, False, False, False], [True, True, True, True]]
    assert topk_valid.tolist() == expected_10
    assert dense_valid.tolist() == expected_10
    assert topk_ids[0, 0, 0].item() == 11
    assert topk_ids[1, :, 0].tolist() == [29, 29, 29, 29]
    assert dense_probs[0, 0].argmax(dim=-1).item() == 11
    assert dense_probs[1].argmax(dim=-1).tolist() == [29, 29, 29, 29]
