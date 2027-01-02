# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Guard recipe operator-tuning benchmark_call declarations and operand restoration.

The dynamic test verifies that PreparedRMSNorm isolates private benchmark
operands across multiple candidates sharing a cached fixture. The AST check
enforces syntactically that .request(...) sites under components/ and recipes/
supply a non-constant benchmark_call= argument unless accounted for in the
exact-count _REVIEWED allowlist; it does not inspect runtime operand values.
"""

import ast
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import torch


def test_rmsnorm_race_restores_private_operands(monkeypatch):
    from hyperflare_recipes.components import rms_norm

    # Give the metadata planner an explicit ordinal without allocating CUDA tensors.
    caps = rms_norm.hyperconnection.Caps
    monkeypatch.setattr(rms_norm.hyperconnection, "Caps",
                        lambda *, device, **kw: caps(device="cuda:0", **kw))
    requests, resources = [], {}

    def resource(_session, key, factory):
        if key not in resources:
            resources[key] = factory()
        return resources[key]

    monkeypatch.setattr(rms_norm, "benchmark_resource", resource)
    sentinel = torch.full((4, 5120), 0.5, dtype=torch.float32)
    source = sentinel.clone()
    output = torch.full_like(source, -1, dtype=torch.bfloat16)
    session = SimpleNamespace(prepare=requests.extend)
    rms_norm.PreparedRMSNorm(source, torch.ones(5120), output, eps=1e-6,
                             session=session, name="prefill.norm")
    request, = requests
    plan = request.plan
    space = plan.contract.configure(plan.query, device=None)
    assert len(tuple(plan.contract.iterate(space))) > 1

    class CpuNorm:
        def launch(self, x, weight, out, *, eps):
            out.copy_(torch.nn.functional.rms_norm(x, (x.size(-1),), weight, eps))
            x.fill_(float("nan"))

    first_trial = request.benchmark_call(CpuNorm())
    second_trial = request.benchmark_call(CpuNorm())
    assert first_trial.owners[0] is second_trial.owners[0]
    fixture = first_trial.owners[0]
    assert fixture.arguments[0].untyped_storage().data_ptr() != source.untyped_storage().data_ptr()
    assert fixture.arguments[2].untyped_storage().data_ptr() != output.untyped_storage().data_ptr()

    first_trial.produce()
    first_trial.run()
    first = first_trial.output.clone()
    assert torch.isfinite(first).all() and first.std() > 0
    assert fixture.arguments[0].isnan().all()

    second_trial.produce()
    second_trial.run()
    torch.testing.assert_close(second_trial.output, first, rtol=0, atol=0)
    assert torch.equal(source, sentinel) and (output == -1).all()


def test_tether_ple_lookup_has_only_one_candidate():
    """A second lookup implementation would require a private benchmark fixture."""
    from b12x.sequence import ple_embedding

    from hyperflare_recipes.recipes.qwen38.geometry import QWEN4_35B_GEOMETRY as model
    from hyperflare_recipes.recipes.qwen38.ple import _caps

    config = dict(
        eos_token_id=248044, vocab_size=model.vocab_size, ngram_size=3, heads_per_ngram=8,
        ngram_vocab_size_base=model.ple_base_table_size, ple_embed_dim=model.ple_embed_dim,
        make_ngram_vocab_size_divisible_by=model.ple_table_alignment,
    )
    for quant_mode in ("nvfp4_group16", "fp8_e4m3_per_tensor"):
        for batch in (1, 2, 16):
            plan = ple_embedding.plan(_caps(config, "cuda:0", batch, batch, quant_mode=quant_mode))
            space = plan.contract.configure(plan.query, device=None)
            assert [candidate.backend for _, candidate in plan.contract.iterate(space)] == ["triton"]


def test_glm54_fixed_plans_have_only_one_candidate():
    """Verify GLM-5.4 fixed allowlisted plans expose a single backend candidate."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    from b12x.attention import sparse_mla
    from b12x.attention._shared import mrope
    from b12x.attention.dsa_indexer import glm_unpooled

    with FakeTensorMode():
        latent = torch.empty((4, 512), dtype=torch.bfloat16, device="cuda:0")
        k_pe = torch.empty((4, 64), dtype=torch.bfloat16, device="cuda:0")
        cache = torch.empty((2, 64, 656), dtype=torch.uint8, device="cuda:0")
        slots = torch.empty((4,), dtype=torch.int64, device="cuda:0")
        writer_plan = sparse_mla.plan_glm_nsa_cache_writer(latent, k_pe, cache, slots)
    assert len(tuple(writer_plan.contract.iterate(writer_plan.contract.configure(writer_plan.query, device=None)))) == 1

    for plan in (
        glm_unpooled.plan_write_keys("cuda:0"),
        glm_unpooled.plan_prepare_queries("cuda:0"),
        mrope.plan_mrope(device="cuda:0", position_axes=3),
        mrope.plan_mrope(device="cuda:0", position_axes=1),
    ):
        space = plan.contract.configure(plan.query, device=None)
        assert [candidate.backend for _, candidate in plan.contract.iterate(space)] == ["triton"]


def test_mistral5_fixed_plans_have_only_one_candidate():
    """Verify Mistral 5 fixed allowlisted plans expose a single backend candidate."""
    from b12x.comm.pcie import _owner_preparation

    from hyperflare_recipes.recipes.mistral5.persistent_finish import (
        M5_FINISH_TUNING,
        Mistral5FinishQuery,
    )
    from hyperflare_recipes.recipes.mistral5.persistent_gdp import (
        M5_GDP_WO_AR_TUNING,
        Mistral5GdpWoArQuery,
    )
    from hyperflare_recipes.recipes.mistral5.persistent_routed import (
        M5_COMPACT_PREFILL_TUNING,
        M5_ROUTED_LOCAL_TUNING,
        Mistral5CompactPrefillQuery,
        Mistral5RoutedLocalQuery,
    )

    for contract, query in (
        (
            M5_FINISH_TUNING,
            Mistral5FinishQuery(
                hidden_size=4096, latent_dim=1024, shared_inter=4096, world_size=1,
                compile_max_tokens=1, latent_transport="bypass", mlp_transport="bypass",
                fuse_shared=False, absorb_mwr=False, epilogue_mode=0, store_streams=False,
                has_read2=False, emit_next_mxfp8=False, active_mode=0, num_banks=1,
            ),
        ),
        (
            M5_GDP_WO_AR_TUNING,
            Mistral5GdpWoArQuery(
                hidden_size=4096, output_dim=4096, world_size=1, compile_max_tokens=1,
                transport="bypass", input_is_mxfp8=False, epilogue_mode=0,
                store_streams=False, has_read2=False, emit_next_mxfp8=False, num_banks=1,
            ),
        ),
        (
            M5_ROUTED_LOCAL_TUNING,
            Mistral5RoutedLocalQuery(
                hidden_size=4096, latent_dim=1024, inter_local=1024, experts=128, top_k=4,
                compile_max_tokens=1, weight_pack="mxfp4", csf_inline=False, has_bias=False,
                bias_is_bf16=False, bias_in_logit_space=False, ascending_tie_break=False,
                active_mode=0,
            ),
        ),
        (
            M5_COMPACT_PREFILL_TUNING,
            Mistral5CompactPrefillQuery(
                latent_dim=1024, inter_local=1024, experts=128, top_k=4, max_tokens=16,
                w2_format="e4m1", weight_pack="mxfp4",
            ),
        ),
    ):
        space = contract.configure(query, device=None)
        assert len(tuple(contract.iterate(space))) == 1

    assert [knob.values for knob in _owner_preparation.TUNING.knobs] == [("native",)]


# Fixed or pinned declarations and collectives with plan-owned benchmarks.
# Scope entries to exact per-owner/plan counts, not a file: adding a
# benchmark to one declaration makes its allowlist entry stale and fails the
# check rather than silently excusing an unrelated omission.
_REVIEWED: dict[str, dict[str, int]] = {
    "components.collectives": {
        "PreparedAllReduce": 1,
        "PreparedReduceScatter": 1,
        "PreparedGatherShards": 1,
        "PreparedAllToAll": 1,
        "PreparedRowToColAllToAll": 1,
        "PreparedAllReduceRMSNorm": 1,
        "PreparedAllReduceAdd": 1,
        "PreparedAllGather": 4,  # DMA, SM-P2P, RoCE, and column-gather declarations
        "PreparedVarlenGather": 1,
        "PreparedDynamicDcpReconstruct": 1,
    },
    "components.compressed_mla": {"PreparedCompressedCacheWriter": 1},
    "components.dense_epilogues": {"PreparedFusedActDown:self.act_plan": 1},
    "components.embedding": {"PreparedEmbedding": 1},
    "components.fp8_indexer": {"PreparedFP8Indexer:self.query_plan": 1},
    "components.gated_delta": {"PreparedGDN:self.fused_verify_plan": 1},
    "components.gdn_prefill_sm103": {"PreparedGdnPrefill:plan": 1},
    "components.head_exchange": {"PreparedLseReduceScatter": 1},
    "components.inkling2_router_ops": {"PreparedInkling2SplitKRouter": 1},
    "components.inkling2_vec_residual": {"PreparedVecResidualMix": 1},
    "components.linear": {
        "QuantizedProjection:self.quantizer_plan": 1,
        "BatchedQuantizedProjection:plan": 1,
    },
    "components.mega_attention": {
        "PreparedMegaAttention": 1,
        "MegaAttentionDecoder:op_plan": 1,
    },
    "components.megamoe": {"PreparedMegaMoe": 1},
    "components.mhc": {
        "PreparedMHCCombineNormMXFP8": 1,
        "PreparedMHCPost": 1,
    },
    "components.mlp": {
        "PreparedMLP:self.activation_plan": 1,
        "PreparedUngatedMLP:self.activation_plan": 1,
    },
    "components.moe": {
        "PreparedMoeCombineNorm": 1,
        "PreparedRouter": 1,
    },
    "components.paged_attention": {
        "PreparedFusedRoPENVFP4KVWriter": 1,
        "PreparedPagedKVWriter": 1,
    },
    "components.paged_tma": {"PreparedTma": 1},
    "components.peer_record_gather": {"PreparedPeerRecordGather": 1},
    "components.rms_norm": {"PreparedTorchRMSNorm": 1},
    "components.row_ownership": {
        "PreparedCandidateOwnerStage": 1,
        "PreparedOwnedRowAllGather": 1,
    },
    "components.row_topk": {"PreparedRowTopK": 1},
    "components.sm103_mhc_overlap": {
        "FastRMSNormF8:op_plan": 1,
        "_declare_mhc_seam_plans:op_plan": 1,
    },
    "components.sm103_router": {"declare_sm103_router_plans:plan": 1},
    "components.sparse_mla": {
        "PreparedLatentCacheWriter": 1,
        "PreparedGlmNsaLatentCacheWriter": 1,
        "PreparedSparseMLA": 1,
    },
    "components.sparse_mla_sm103": {"_CakeAttention": 1},
    "components.tiered_moe.experts": {
        "PreparedTieredRoutedExperts:dp_plan": 3,  # direct-pool NVFP4 decode, W4A8 decode, and prefill plans
    },
    "components.window_staging": {"PreparedWindowStaging": 1},
    "recipes.deepseek41.attention": {"PreparedCompressor": 1},
    "recipes.deepseek41.dcp": {
        "PreparedDCPKVGather:self.plan_no_req": 1,
        "PreparedDCPKVGather:self.plan_req": 1,
    },
    "recipes.deepseek41.decoder": {
        "PreparedLayer:self.attn_quantizer_plan": 1,
        "PreparedLayer:self.ffn_quantizer_plan": 2,  # routed and shared FFN quantizer plans
        "_PreparedRankMajorKVGather": 1,  # pcie.plan collective with plan-owned benchmark
    },
    "recipes.deepseek41.engram": {
        "PreparedEngram:self.mix_plan": 1,
        "PreparedEngram:self.mix_blocks4_plan": 1,  # fixed single-candidate hyperconnection plan
    },
    "recipes.glm53.indexer": {
        "PreparedGlmIndexer:self.query_plan": 1,
        "PreparedGlmIndexer:self.pool_plan": 1,
        "PreparedGlmIndexer:self.expand_plan": 1,
    },
    "recipes.glm53.kda": {"PreparedGlmKDA:self.fused_plan": 1},
    "recipes.glm54.dcp": {
        "Glm54DcpHeadExchange:ag_plan": 1,
    },
    "recipes.glm54.indexer": {
        "PreparedGlm54Indexer:self.key_plan": 1,
        "PreparedGlm54Indexer:self.query_plan": 1,
    },
    "recipes.glm54.mla": {
        "_declare_mrope_plan:plan": 1,
        "PreparedGlm54MLA:self._absorb_key_plan": 1,
    },
    "recipes.kimi3.kda": {"PreparedKDA:self.fused_plan": 1},
    "recipes.kimi3.routing": {
        "PreparedRouteGather": 2,  # forward and backward route-gather declarations
        "PreparedRouteGather:self.select_plan": 1,
    },
    "recipes.kimi31.local_slots": {"PreparedLocalSlots:plan": 1},
    "recipes.mistral5.attention": {"PreparedSparseMQA:fp8_kv_plan": 1},  # Fixed Triton FP8 block-128 KV writer.
    "recipes.mistral5.dcp": {"PreparedMistral5DCPRecon": 1},  # Fixed pcie.owner_plan collective verified above.
    "recipes.mistral5.mtp": {"_MTPCacheWriteLane:fp8_kv_plan": 1},  # Fixed Triton FP8 block-128 KV writer.
    "recipes.mistral5.persistent_finish": {"PreparedMistral5Finish": 1},  # Fixed single-candidate plan verified above.
    "recipes.mistral5.persistent_gdp": {"PreparedMistral5GdpWoAr": 1},  # Fixed single-candidate plan verified above.
    "recipes.mistral5.persistent_routed": {
        "PreparedMistral5RoutedLocal": 1,  # Fixed single-candidate plan verified above.
        "PreparedMistral5CompactPrefillExperts": 1,  # Fixed single-candidate plan verified above.
    },
    "recipes.qwen38.attention": {"PreparedAttention:self.writer": 1},
    "recipes.qwen38.qsa_sharded": {"PreparedShardedQSA:self.select_plan": 1},
    "recipes.qwen38.tether": {"PreparedTetherPLELookup": 1},  # Fixed Triton lookup verified above.
}


def _scan_benchmark_requests(
    package_root: Path,
    subdirs: tuple[str, ...],
    reviewed_map: dict[str, dict[str, int]],
) -> tuple[list[str], list[str]]:
    """Return (missing, stale) violations for .request(...) calls under subdirs."""
    missing: list[str] = []
    stale: list[str] = []
    seen_modules: set[str] = set()
    for subdir in subdirs:
        scan_root = package_root / subdir
        if not scan_root.exists():
            continue
        for path in sorted(scan_root.rglob("*.py")):
            module = ".".join(path.relative_to(package_root).with_suffix("").parts)
            seen_modules.add(module)
            reviewed = Counter(reviewed_map.get(module, {}))
            for owner in ast.parse(path.read_bytes(), filename=str(path)).body:
                for node in ast.walk(owner):
                    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                            and node.func.attr == "request"):
                        continue
                    if any(kw.arg == "benchmark_call" and not isinstance(kw.value, ast.Constant)
                           for kw in node.keywords):
                        continue
                    receiver = ast.unparse(node.func.value)
                    key = getattr(owner, "name", "<module>")
                    if receiver != "self.plan":
                        key += ":" + receiver
                    if reviewed[key]:
                        reviewed[key] -= 1
                    else:
                        missing.append(f"{module}:{node.lineno} {key}")
            stale.extend(
                f"{module} {key} (x{count})"
                for key, count in sorted(reviewed.items())
                if count
            )
    stale.extend(
        f"{module} (module missing)"
        for module in sorted(set(reviewed_map) - seen_modules)
    )
    return missing, stale


def test_recipe_requests_supply_benchmarks_unless_reviewed():
    """Syntactically require non-constant benchmark_call= unless allowlisted with exact count."""
    root = Path(__file__).resolve().parents[2] / "hyperflare_recipes"
    missing, stale = _scan_benchmark_requests(root, ("components", "recipes"), _REVIEWED)
    assert not missing, f"Supply a representative benchmark or verify a fixed plan: {missing}"
    assert not stale, f"Remove stale _REVIEWED allowlist entries: {stale}"


def test_benchmark_contract_scanner_flags_omissions_and_stale_allowlist(tmp_path):
    """Negative-control checks for omitted benchmark_call, constant None, and stale entries."""
    comp = tmp_path / "components"
    comp.mkdir()
    (comp / "sample.py").write_text(
        "class Op:\n"
        "    def build(self, bench):\n"
        "        self.plan.request(name=\"ok\", prepare_call=bench, benchmark_call=bench)\n"
        "        self.plan.request(name=\"omitted\", prepare_call=bench)\n"
        "        self.plan.request(name=\"none_kw\", prepare_call=bench, benchmark_call=None)\n"
        "        self.extra.request(name=\"allowlisted\", prepare_call=bench)\n",
        encoding="utf-8",
    )
    missing, stale = _scan_benchmark_requests(
        tmp_path,
        ("components", "recipes"),
        {
            "components.sample": {"Op:self.extra": 2},
            "recipes.deleted": {"OldOp": 1},
        },
    )
    assert missing == [
        "components.sample:4 Op",
        "components.sample:5 Op",
    ]
    assert stale == [
        "components.sample Op:self.extra (x1)",
        "recipes.deleted (module missing)",
    ]
