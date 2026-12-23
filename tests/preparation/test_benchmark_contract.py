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


def test_prepared_router_route_topk_has_only_one_candidate():
    """PreparedRouter wraps fixed single-candidate moe.route_topk; multi-candidate plans need a fixture."""
    from b12x.moe import fused_moe
    from b12x.preparation import DeviceIdentity, autotune_effort

    devices = (
        DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000"),
        DeviceIdentity("nvidia", (12, 1), 48, "GB10"),
        None,
    )
    for effort in ("default", "audit"):
        with autotune_effort(effort):
            for has_valid_tokens in (False, True):
                plan = fused_moe.plan_route_topk(
                    fused_moe.RouteTopKInvocation(
                        num_tokens=16,
                        num_experts=256,
                        top_k=8,
                        logits_dtype="bfloat16",
                        score_func="sigmoid",
                        renormalize=True,
                        routed_scaling_factor=1.0,
                        has_correction_bias=True,
                        has_image_correction_bias=False,
                        has_image_mask=False,
                        has_valid_tokens=has_valid_tokens,
                        logits_row_stride=256,
                        topk_row_stride=8,
                        ids_row_stride=8,
                        weights_row_stride=8,
                    )
                )
                for device in devices:
                    space = plan.contract.configure(plan.query, device=device)
                    assert [candidate.backend for _, candidate in plan.contract.iterate(space)] == ["triton"]


def test_sparse_mla_benchmark_call_uses_private_full_length_operands(monkeypatch):
    """PreparedSparseMLA benchmarks private finite full-width operands and never reads zeroed scratch."""
    import gc
    import weakref

    from b12x.attention import sparse_mla
    from b12x.attention._shared.mla.traits import ModelType, ScaleFormat
    from b12x.attention.sparse_mla._scratch import plan_sparse_mla_scratch
    from b12x.preparation import DeviceIdentity, autotune_effort

    from hyperflare_recipes.components import sparse_mla as sparse_mla_component

    rows, heads, width = 2, 16, 130
    caps = sparse_mla.Caps(
        device="cpu",
        num_q_heads=heads,
        max_q_rows=rows,
        max_width=width,
        softmax_scale=256**-0.5,
        kv_dtype=torch.uint8,
        head_dim=512,
        v_head_dim=512,
        page_size=64,
        model_type=ModelType.GLM_NEXT,
        scale_format=ScaleFormat.ARBITRARY_FP32,
        cache_record_bytes=528,
        has_attention_sink=True,
        mode="decode",
    )
    # Mirror export-time zeroed scratch tensors (all-zero lengths and cache).
    query = torch.zeros((rows, heads, 512), dtype=torch.bfloat16)
    cache = torch.zeros((1, 64, 528), dtype=torch.uint8)
    selected = torch.zeros((rows, width), dtype=torch.int32)
    cache_lengths = torch.zeros((rows,), dtype=torch.int32)
    selected_lengths = torch.zeros((rows,), dtype=torch.int32)
    output = torch.full((rows, heads, 512), -1.0, dtype=torch.bfloat16)
    sink = torch.full((heads,), 0.5, dtype=torch.float32)

    requests, finalizers = [], []
    session = SimpleNamespace(prepare=requests.extend)
    monkeypatch.setattr(
        sparse_mla_component,
        "register_finalizer",
        lambda _session, callback, **_kw: finalizers.append(callback),
    )
    layout = plan_sparse_mla_scratch(caps)
    workspace = torch.empty(layout.scratch_specs()[0].nbytes, dtype=torch.uint8)
    with autotune_effort("default"):
        sparse_mla_component.PreparedSparseMLA(
            query,
            cache,
            selected,
            cache_lengths,
            selected_lengths,
            output,
            caps=caps,
            session=session,
            name="decode.sparse_mla",
            workspace=workspace,
            attention_sink=sink,
        )
    assert len(finalizers) == 1
    request, = requests
    assert request.benchmark_call is not None
    assert request.benchmark_call is not request.prepare_call
    assert request.benchmark_call is not request.plan._benchmark_call
    sm120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000")
    space = request.plan.contract.configure(request.plan.query, device=sm120)
    assert len(tuple(request.plan.contract.iterate(space))) > 1

    seen = []

    class CpuSparseMlaState:
        def scratch_specs(self):
            return layout.scratch_specs()

        def bind(self, **kwargs):
            return layout.bind(**kwargs)

        def run(self, runtime, *, kv_cache, attention_sink=None):
            seen.append((runtime, kv_cache, attention_sink))
            runtime.q.fill_(float("nan"))
            return runtime.scratch.output_buffer[:rows, :heads]

    first_trial = request.benchmark_call(CpuSparseMlaState())
    second_trial = request.benchmark_call(CpuSparseMlaState())
    assert first_trial.owners[0] is second_trial.owners[0]
    fixture_ref = weakref.ref(first_trial.owners[0])

    first_trial.produce()
    first_trial.run()
    rt0, kv0, sink0 = seen[0]
    assert rt0.q.untyped_storage().data_ptr() != query.untyped_storage().data_ptr()
    assert kv0.untyped_storage().data_ptr() != cache.untyped_storage().data_ptr()
    assert torch.equal(rt0.nsa_cache_seqlens_int32, torch.full((rows,), width, dtype=torch.int32))
    assert torch.equal(rt0.cache_seqlens_int32, torch.full((rows,), 192, dtype=torch.int32))
    assert torch.equal(rt0.selected_indices, torch.arange(width, dtype=torch.int32).unsqueeze(0).expand(rows, width))
    assert kv0.shape == (3, 64, 528) and kv0.count_nonzero().item() > 0
    assert sink0 is not None and sink0.untyped_storage().data_ptr() != sink.untyped_storage().data_ptr()
    assert rt0.q.isnan().all()

    second_trial.produce()
    assert torch.isfinite(rt0.q).all() and rt0.q.abs().max().item() > 0
    second_trial.run()

    # Caller serving buffers remain untouched.
    assert not query.count_nonzero()
    assert not cache.count_nonzero()
    assert not selected.count_nonzero()
    assert not cache_lengths.count_nonzero()
    assert not selected_lengths.count_nonzero()
    assert (output == -1.0).all()
    assert (sink == 0.5).all()

    seen.clear()
    del rt0, kv0, sink0, first_trial, second_trial
    gc.collect()
    assert fixture_ref() is None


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
        "_DynamicReconOp": 1,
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
    "recipes.kimi3.kda": {"PreparedKDA:self.fused_plan": 1},
    "recipes.kimi3.routing": {
        "PreparedRouteGather": 2,  # forward and backward route-gather declarations
        "PreparedRouteGather:self.select_plan": 1,
    },
    "recipes.kimi31.local_slots": {"PreparedLocalSlots:plan": 1},
    "recipes.mistral5.attention": {"PreparedSparseMQA:fp8_kv_plan": 1},  # Fixed Triton FP8 block-128 KV writer.
    "recipes.qwen38.attention": {"PreparedAttention:self.writer": 1},
    "recipes.qwen38.ple": {"PreparedPLE:plan": 1},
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
