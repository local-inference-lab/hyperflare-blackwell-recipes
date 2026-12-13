# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA and tensor-parallel numerical parity tests for the Ergo recipe."""

from __future__ import annotations

import math
import os

import pytest
import torch

from hyperflare_recipes.reference.ergo import (
    create_synthetic_checkpoint,
    create_synthetic_dspark_checkpoint,
    dspark_reference_forward,
    reference_forward,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires FLARE_RUN_CUDA_TESTS=1 and an assigned CUDA_VISIBLE_DEVICES",
)


def _reference_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    rstd = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)
    return xf * rstd * weight.float()


@pytest.mark.parametrize("has_shared", [False, True])
def test_ergo_residual_kernels_cuda_parity(has_shared):
    from hyperflare_recipes.recipes.ergo.residual import (
        PreparedInitialRMSNorm,
        PreparedResidualBoundary,
        residual_coefficients,
    )

    tokens, hidden, eps = 19, 512, 1e-12
    torch.manual_seed(42 + int(has_shared))
    emb = torch.randn((tokens, hidden), dtype=torch.float32, device="cuda")
    w0 = 1.0 + 0.1 * torch.randn((hidden,), dtype=torch.float32, device="cuda")

    init_norm = PreparedInitialRMSNorm(emb, w0, eps=eps)
    got_init = init_norm(emb)
    exp_init = _reference_rms_norm(emb, w0, eps).to(torch.bfloat16)
    torch.testing.assert_close(got_init, exp_init, rtol=1e-2, atol=1e-2)

    branch = torch.randn((tokens, hidden), dtype=torch.bfloat16, device="cuda")
    residual = torch.randn((tokens, hidden), dtype=torch.float32, device="cuda")
    post_w = 1.0 + 0.1 * torch.randn((hidden,), dtype=torch.float32, device="cuda")
    next_w = 1.0 + 0.1 * torch.randn((hidden,), dtype=torch.float32, device="cuda")
    scale = torch.randn((hidden,), dtype=torch.float32, device="cuda") * 2.0
    b_coef, r_coef = residual_coefficients(scale)
    shared = torch.randn((tokens, hidden), dtype=torch.bfloat16, device="cuda") if has_shared else None
    shared_w = (1.0 + 0.1 * torch.randn((hidden,), dtype=torch.float32, device="cuda")) if has_shared else None

    boundary = PreparedResidualBoundary(
        branch,
        residual,
        post_weight=post_w,
        branch_coef=b_coef,
        residual_coef=r_coef,
        next_weight=next_w,
        eps=eps,
        shared_scale=shared_w,
    )
    got_res, got_next = boundary(branch, residual, shared=shared)

    eff_branch = branch
    if has_shared:
        shared_normed = _reference_rms_norm(shared, shared_w, eps).to(torch.bfloat16)
        eff_branch = (branch.float() + shared_normed.float()).to(torch.bfloat16)
    post_normed = _reference_rms_norm(eff_branch, post_w, eps)
    exp_res = b_coef * post_normed + r_coef * residual
    exp_next = _reference_rms_norm(exp_res, next_w, eps).to(torch.bfloat16)

    torch.testing.assert_close(got_res, exp_res, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(got_next, exp_next, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("apply_rope,global_scale,pos_offset", [
    (True, None, 0),
    (True, None, 900_000),
    (False, None, 0),
    (False, 1.5, 0),
])
def test_ergo_qk_norm_rope_cuda_parity(apply_rope, global_scale, pos_offset):
    from hyperflare_recipes.recipes.ergo.attention import PreparedQKNormRoPE, rotary_inv_freq

    tokens, q_heads, kv_heads, head_dim, eps = 13, 8, 2, 128, 1e-12
    torch.manual_seed(101 + pos_offset)
    qkv = torch.randn((tokens, (q_heads + 2 * kv_heads) * head_dim), dtype=torch.bfloat16, device="cuda")
    q_w = 1.0 + 0.1 * torch.randn((head_dim,), dtype=torch.float32, device="cuda")
    k_w = 1.0 + 0.1 * torch.randn((head_dim,), dtype=torch.float32, device="cuda")
    positions = torch.arange(pos_offset, pos_offset + tokens, dtype=torch.int32, device="cuda")
    inv_freq = rotary_inv_freq(head_dim, 1_000_000.0, "cuda") if apply_rope else None

    op = PreparedQKNormRoPE(
        qkv,
        q_w,
        k_w,
        positions,
        num_q_heads=q_heads,
        num_kv_heads=kv_heads,
        head_dim=head_dim,
        eps=eps,
        inv_freq=inv_freq,
        global_attention_scale=global_scale,
    )
    got_q, got_k, got_v = op(qkv, positions)

    q_raw, k_raw, v_raw = qkv.view(tokens, q_heads + 2 * kv_heads, head_dim).split((q_heads, kv_heads, kv_heads), dim=1)
    exp_q = _reference_rms_norm(q_raw, q_w, eps).to(torch.bfloat16)
    exp_k = _reference_rms_norm(k_raw, k_w, eps).to(torch.bfloat16)
    if apply_rope:
        angles = positions.double()[:, None] * inv_freq[None, :]
        cos = torch.cos(angles).float()[:, None, :]
        sin = torch.sin(angles).float()[:, None, :]
        for name, t in (("q", exp_q), ("k", exp_k)):
            tf = t.float()
            even, odd = tf[..., 0::2], tf[..., 1::2]
            rot = torch.stack((even * cos - odd * sin, odd * cos + even * sin), dim=-1).flatten(-2).to(torch.bfloat16)
            if name == "q":
                exp_q = rot
            else:
                exp_k = rot
    if global_scale is not None:
        s = torch.tensor(math.sqrt(global_scale), dtype=torch.bfloat16, device="cuda")
        exp_q = exp_q * s
        exp_k = exp_k * s

    torch.testing.assert_close(got_q, exp_q, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(got_k, exp_k, rtol=1e-2, atol=1e-2)
    assert torch.equal(got_v, v_raw)


def _synthetic_ergo_kwargs(quantization: str) -> dict:
    return dict(
        quantization=quantization,
        layers=4,
        hidden=512,
        heads=4,
        kv_heads=2,
        head_dim=128,
        num_dense_blocks=1,
        dense_intermediate=1024,
        moe_intermediate=256,
        shared_intermediate=512,
        num_experts=16,
        top_k=4,
        sliding_window=128,
        global_attention_every_n_layers=4,
        vocab_size=1024,
        seed=2026,
    )


def _stub_frontend(monkeypatch):
    import hyperflare_recipes.recipes.ergo.bootstrap as ergo_bootstrap

    monkeypatch.setattr(
        ergo_bootstrap,
        "runtime_assets",
        lambda _snapshot: {
            "tokenizer": {"path": "synthetic", "sha256": "0" * 64},
            "chat_template": {"text": "", "sha256": "0" * 64},
        },
    )
    monkeypatch.setattr(
        ergo_bootstrap,
        "prepare_frontend",
        lambda _snapshot, *, eos_token_ids: {"eos_token_ids": [1, 248]},
    )


def _run_prefill_and_decode(prepared, prompt: torch.Tensor):
    from ignition.components.sampling import AdmissionBuffers, RequestAdmission

    forwards = next(r for r in prepared.resources if isinstance(r, dict) and "prefill128" in r)
    admission = next(r for r in prepared.resources if isinstance(r, AdmissionBuffers))
    buffers = prepared.buffers

    buffers["request_state_rows"].zero_()
    buffers["request_state_rows"][0, 0] = 1
    buffers["row_slot_ids"].fill_(-1)
    buffers["row_slot_ids"][0] = 0
    buffers["row_generations"].zero_()
    buffers["row_generations"][0] = 1
    buffers["live_rows"].fill_(1)
    buffers["page_tables"].fill_(-1)
    buffers["page_tables"][0, :4] = torch.arange(4, dtype=torch.int32, device=buffers["page_tables"].device)

    req = RequestAdmission(
        generation=1,
        max_new_tokens=32,
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        min_p=0.0,
        repetition_penalty=1.0,
        presence_penalty=0.0,
        frequency_penalty=0.0,
        seed=0,
        eos_token_ids=(1,),
    )
    admission.stage(0, 0, req, prompt[:128].tolist())
    buffers["admission_count"].fill_(1)
    buffers["state_request_slots"][0] = 0
    buffers["state_source_slots"][0] = -1
    buffers["state_destination_slots"][0] = 1
    buffers["state_operation"][0] = 1
    buffers["state_expected_consumed"][0] = 0
    buffers["state_num_ops"].fill_(1)
    forwards["init1"]()

    # Prefill tokens [0..127]
    buffers["token_ids"][:128].copy_(prompt[:128].to(torch.int64))
    buffers["query_lengths"].zero_()
    buffers["query_lengths"][0] = 128
    buffers["sample_enabled"].zero_()
    buffers["sample_enabled"][0] = 1
    prefill_obs = forwards["prefill128"].observe()
    prefill_logits = prefill_obs["target.logits"][0].float().cpu()

    # Decode tokens 128..len(prompt)-1 (crossing the 128-token circular sliding-window boundary)
    decode_logits = []
    for step in range(128, int(prompt.numel())):
        buffers["request_pending_token"][0] = int(prompt[step].item())
        buffers["query_lengths"][0] = 1
        buffers["sample_enabled"][0] = 1
        obs = forwards["decode1"].observe()
        decode_logits.append(obs["target.logits"][0].float().cpu())
    return prefill_logits, torch.stack(decode_logits, dim=0)


def _build_parity_checkpoint(snapshot, quantization: str):
    from safetensors.torch import load_file, save_file

    create_synthetic_checkpoint(snapshot, **_synthetic_ergo_kwargs(quantization))
    # Space per-layer router biases by >1.0 with distinct per-layer permutations so
    # BF16/A8 activation rounding does not flip top-k routing on synthetic random weights.
    tensors = load_file(str(snapshot / "model.safetensors"))
    for layer in range(1, 4):
        key = f"layers.{layer}.feed_forward.router_bias"
        order = torch.roll(torch.arange(tensors[key].numel(), dtype=torch.float32), shifts=3 * layer)
        tensors[key] = order * 2.0
    save_file(tensors, str(snapshot / "model.safetensors"), metadata={"format": "pt"})


@pytest.mark.parametrize(
    ("quantization", "scale_compression"),
    [("mxfp4", None), ("mxfp4", "csf"), ("mxfp8", None)],
)
def test_ergo_single_rank_prefill_decode_and_window_wraparound_parity(
    monkeypatch, tmp_path, quantization, scale_compression
):
    from hyperflare_recipes.parameters import ExpertScaleCompressionParameters
    from hyperflare_recipes.recipes.ergo.bootstrap import PreparationConfig, prepare
    from hyperflare_recipes.recipes.ergo.recipe import ErgoParameters

    _stub_frontend(monkeypatch)
    snapshot = tmp_path / f"ergo-{quantization}-{scale_compression or 'native'}"
    _build_parity_checkpoint(snapshot, quantization)

    params = ErgoParameters(
        max_concurrency=2,
        max_concurrency_limit=2,
        prefill_chunk=128,
        compiled_forwards=False,
        autotune_effort="off",
        expert_scale_compression=ExpertScaleCompressionParameters(encoding=scale_compression),
    )
    config = PreparationConfig(
        parameters=params,
        device=0,
        context=512,
        snapshot_budget_bytes=16 << 20,
    )
    prepared = prepare(snapshot, config)
    try:
        # Exercise prefill (128 tokens) + decode steps past the 128-token circular sliding window.
        prompt = torch.randint(12, 1000, (140,), dtype=torch.int64)
        ref_logits = reference_forward(snapshot, prompt, device="cuda").cpu()

        got_prefill, got_decode = _run_prefill_and_decode(prepared, prompt)
        cos_prefill = torch.nn.functional.cosine_similarity(got_prefill, ref_logits[127].float(), dim=0).item()
        assert cos_prefill > 0.995, f"{quantization} prefill cosine {cos_prefill}"

        for offset in range(got_decode.shape[0]):
            cos_step = torch.nn.functional.cosine_similarity(
                got_decode[offset], ref_logits[128 + offset].float(), dim=0
            ).item()
            assert cos_step > 0.99, f"{quantization} decode step {128 + offset} cosine {cos_step}"
    finally:
        prepared.close()


def test_ergo_single_rank_nvfp4_kv_prefill_decode_and_window_wraparound_parity(monkeypatch, tmp_path):
    from hyperflare_recipes.parameters import KvCacheDtypeParameters
    from hyperflare_recipes.recipes.ergo.bootstrap import PreparationConfig, prepare
    from hyperflare_recipes.recipes.ergo.recipe import ErgoParameters
    from ignition.preparation import contract as c

    if torch.cuda.get_device_capability(0) not in ((12, 0), (12, 1)):
        pytest.skip("nvfp4_4o6k KV cache requires SM120/SM121")
    _stub_frontend(monkeypatch)
    snapshot = tmp_path / "ergo-mxfp4-nvfp4kv"
    _build_parity_checkpoint(snapshot, "mxfp4")

    params = ErgoParameters(
        kv_cache_dtype=KvCacheDtypeParameters(dtype="nvfp4"),
        max_concurrency=2,
        max_concurrency_limit=2,
        prefill_chunk=128,
        compiled_forwards=True,
        autotune_effort="off",
    )
    config = PreparationConfig(
        parameters=params,
        device=0,
        context=512,
        snapshot_budget_bytes=16 << 20,
        kernel_cache=tmp_path / "kcache",
    )
    prepared = prepare(snapshot, config)
    try:
        assert prepared.memory_report["kv_dtype"] == "nvfp4_4o6k"
        # 1 global layer, H_kv=2, D=128, P=128: FP8=65,536 B -> NVFP4=36,864 B (-43.75%).
        assert prepared.memory_report["page_bytes"] == 36_864
        codec_fields = prepared.server_config["model_contract"]["cache"]["codec_layout"]["fields"]
        paged_fields = [f for f in codec_fields if f["buffer"].startswith("cache.layer")]
        assert len(paged_fields) == 4
        assert all(f["encoding"] == c.CodecEncoding.BYTES for f in paged_fields)

        prompt = torch.randint(12, 1000, (140,), dtype=torch.int64)
        ref_logits = reference_forward(snapshot, prompt, device="cuda").cpu()

        got_prefill, got_decode = _run_prefill_and_decode(prepared, prompt)
        cos_prefill = torch.nn.functional.cosine_similarity(got_prefill, ref_logits[127].float(), dim=0).item()
        assert cos_prefill > 0.99, f"nvfp4 prefill cosine {cos_prefill}"

        for offset in range(got_decode.shape[0]):
            cos_step = torch.nn.functional.cosine_similarity(
                got_decode[offset], ref_logits[128 + offset].float(), dim=0
            ).item()
            assert cos_step > 0.985, f"nvfp4 decode step {128 + offset} cosine {cos_step}"
    finally:
        prepared.close()


def _tp2_worker(
    rank: int,
    snapshot_str: str,
    rendezvous: str,
    prompt_list: list[int],
    out_path: str,
    scale_compression: str | None = None,
):
    from datetime import timedelta
    from pathlib import Path

    import torch.distributed as dist

    import hyperflare_recipes.recipes.ergo.bootstrap as ergo_bootstrap
    from hyperflare_recipes.parameters import ExpertScaleCompressionParameters
    from hyperflare_recipes.recipes.ergo.bootstrap import PreparationConfig, prepare_rank
    from hyperflare_recipes.recipes.ergo.recipe import ErgoParameters

    ergo_bootstrap.runtime_assets = lambda _snapshot: {
        "tokenizer": {"path": "synthetic", "sha256": "0" * 64},
        "chat_template": {"text": "", "sha256": "0" * 64},
    }
    ergo_bootstrap.prepare_frontend = lambda _snapshot, *, eos_token_ids: {"eos_token_ids": [1, 248]}

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(minutes=5),
    )
    try:
        params = ErgoParameters(
            max_concurrency=2,
            max_concurrency_limit=2,
            prefill_chunk=128,
            compiled_forwards=False,
            autotune_effort="off",
            expert_scale_compression=ExpertScaleCompressionParameters(encoding=scale_compression),
        )
        config = PreparationConfig(
            parameters=params,
            devices=(0, 1),
            context=512,
            snapshot_budget_bytes=16 << 20,
        )
        prepared = prepare_rank(Path(snapshot_str), config, rank=rank, group=dist.group.WORLD)
        try:
            prompt = torch.tensor(prompt_list, dtype=torch.int64)
            prefill_logits, decode_logits = _run_prefill_and_decode(prepared, prompt)
            torch.cuda.synchronize()
            if rank == 0:
                torch.save({"prefill": prefill_logits, "decode": decode_logits}, out_path)
        finally:
            prepared.close()
    finally:
        dist.destroy_process_group()


def _ensure_tests_on_pythonpath():
    from pathlib import Path
    import sys

    tests_dir = str(Path(__file__).resolve().parents[2])
    if tests_dir not in sys.path:
        sys.path.insert(0, tests_dir)
    current = os.environ.get("PYTHONPATH", "")
    parts = [p for p in current.split(os.pathsep) if p]
    if tests_dir not in parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([tests_dir, *parts])


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_TP_CUDA_TESTS") != "1",
    reason="requires FLARE_RUN_TP_CUDA_TESTS=1 and at least two assigned GPUs in CUDA_VISIBLE_DEVICES",
)
@pytest.mark.parametrize(
    ("quantization", "scale_compression"),
    [("mxfp4", None), ("mxfp4", "csf"), ("mxfp8", None)],
)
def test_ergo_tp2_prefill_decode_parity(tmp_path, quantization, scale_compression):
    import torch.multiprocessing as mp

    _ensure_tests_on_pythonpath()
    label = f"{quantization}-{scale_compression or 'native'}"
    snapshot = tmp_path / f"ergo-tp2-{label}"
    _build_parity_checkpoint(snapshot, quantization)

    prompt = torch.randint(12, 1000, (136,), dtype=torch.int64)
    ref_logits = reference_forward(snapshot, prompt, device="cuda").cpu()

    rendezvous = f"file://{tmp_path / f'rendezvous-{label}'}"
    out_path = str(tmp_path / f"tp2-logits-{label}.pt")
    mp.spawn(
        _tp2_worker,
        args=(str(snapshot), rendezvous, prompt.tolist(), out_path, scale_compression),
        nprocs=2,
        join=True,
    )

    saved = torch.load(out_path, weights_only=True)
    cos_prefill = torch.nn.functional.cosine_similarity(saved["prefill"], ref_logits[127].float(), dim=0).item()
    assert cos_prefill > 0.995, f"{quantization} TP2 prefill cosine {cos_prefill}"
    for offset in range(saved["decode"].shape[0]):
        cos_step = torch.nn.functional.cosine_similarity(
            saved["decode"][offset], ref_logits[128 + offset].float(), dim=0
        ).item()
        assert cos_step > 0.99, f"{quantization} TP2 decode step {128 + offset} cosine {cos_step}"


def _run_dspark_draft_and_greedy_rounds(prepared, prompt: torch.Tensor, *, rounds: int = 3):
    from hyperflare_recipes.components.paged_batch import Metadata
    from ignition.components.sampling import AdmissionBuffers, RequestAdmission

    forwards = next(r for r in prepared.resources if isinstance(r, dict) and "prefill128" in r)
    admission = next(r for r in prepared.resources if isinstance(r, AdmissionBuffers))
    buffers = prepared.buffers
    device = buffers["page_tables"].device

    buffers["request_state_rows"].zero_()
    buffers["request_state_rows"][0, 0] = 1
    buffers["row_slot_ids"].fill_(-1)
    buffers["row_slot_ids"][0] = 0
    buffers["row_generations"].zero_()
    buffers["row_generations"][0] = 1
    buffers["live_rows"].fill_(1)
    buffers["page_tables"].fill_(-1)
    buffers["page_tables"][0, :4] = torch.arange(4, dtype=torch.int32, device=device)

    req = RequestAdmission(
        generation=1,
        max_new_tokens=32,
        temperature=1.0,
        top_p=1.0,
        top_k=1,
        min_p=0.0,
        repetition_penalty=1.0,
        presence_penalty=0.0,
        frequency_penalty=0.0,
        seed=0,
        eos_token_ids=(1,),
    )
    admission.stage(0, 0, req, prompt[:128].tolist())
    buffers["admission_count"].fill_(1)
    buffers["state_request_slots"][0] = 0
    buffers["state_source_slots"][0] = -1
    buffers["state_destination_slots"][0] = 1
    buffers["state_operation"][0] = 1
    buffers["state_expected_consumed"][0] = 0
    buffers["state_num_ops"].fill_(1)
    forwards["init1"]()

    # Prefill tokens [0..127], which runs target prefill + PreparedContext into draft BF16 paged KV cache.
    buffers["token_ids"][:128].copy_(prompt[:128].to(torch.int64))
    buffers["query_lengths"].zero_()
    buffers["query_lengths"][0] = 128
    buffers["sample_enabled"].zero_()
    buffers["sample_enabled"][0] = 1
    prefill_obs = forwards["prefill128"].observe()
    first_token = int(prefill_obs["target.logits"][0].argmax().item())

    # Verify PreparedDraft directly on [first_token, mask, mask, mask] against reference.
    spec_forward = forwards["speculative1x5-tokens5"]
    block_ids = torch.tensor([[first_token, 4, 4, 4]], dtype=torch.int64, device=device)
    draft_meta = Metadata.pack(
        torch.tensor([128], dtype=torch.int64, device=device),
        torch.tensor([4], dtype=torch.int32, device=device),
        torch.tensor([1], dtype=torch.int32, device=device),
        buffers["page_tables"][:1],
        block_ids,
        torch.tensor([1], dtype=torch.int32, device=device),
        token_capacity=4,
        sample_count=4,
    )
    local_draft_logits, _, _ = spec_forward.draft(draft_meta)
    local_draft_logits = local_draft_logits.float().cpu()

    # Run greedy speculative rounds end-to-end and collect all emitted tokens.
    emitted = [first_token]
    for _ in range(rounds):
        buffers["query_lengths"][0] = 5
        obs = spec_forward.observe()
        count = int(obs["commit.emitted_count"][0].item())
        assert 1 <= count <= 5
        emitted.extend(int(obs["commit.emitted_ids"][0, j].item()) for j in range(count))
    return first_token, local_draft_logits, emitted


def _run_plain_greedy_decode(prepared, prompt: torch.Tensor, count: int) -> list[int]:
    from ignition.components.sampling import AdmissionBuffers, RequestAdmission

    forwards = next(r for r in prepared.resources if isinstance(r, dict) and "prefill128-no-mtp" in r)
    admission = next(r for r in prepared.resources if isinstance(r, AdmissionBuffers))
    buffers = prepared.buffers
    device = buffers["page_tables"].device

    buffers["request_state_rows"].zero_()
    buffers["request_state_rows"][0, 0] = 1
    buffers["row_slot_ids"].fill_(-1)
    buffers["row_slot_ids"][0] = 0
    buffers["row_generations"].zero_()
    buffers["row_generations"][0] = 2
    buffers["live_rows"].fill_(1)
    buffers["page_tables"].fill_(-1)
    buffers["page_tables"][0, :4] = torch.arange(4, dtype=torch.int32, device=device)

    req = RequestAdmission(
        generation=2,
        max_new_tokens=32,
        temperature=1.0,
        top_p=1.0,
        top_k=1,
        min_p=0.0,
        repetition_penalty=1.0,
        presence_penalty=0.0,
        frequency_penalty=0.0,
        seed=0,
        eos_token_ids=(1,),
    )
    admission.stage(0, 0, req, prompt[:128].tolist())
    buffers["admission_count"].fill_(1)
    buffers["state_request_slots"][0] = 0
    buffers["state_source_slots"][0] = -1
    buffers["state_destination_slots"][0] = 1
    buffers["state_operation"][0] = 1
    buffers["state_expected_consumed"][0] = 0
    buffers["state_num_ops"].fill_(1)
    forwards["init1-no-mtp"]()

    buffers["token_ids"][:128].copy_(prompt[:128].to(torch.int64))
    buffers["query_lengths"].zero_()
    buffers["query_lengths"][0] = 128
    buffers["sample_enabled"].zero_()
    buffers["sample_enabled"][0] = 1
    prefill_obs = forwards["prefill128-no-mtp"].observe()
    emitted = [int(prefill_obs["target.logits"][0].argmax().item())]
    for _ in range(count - 1):
        buffers["query_lengths"][0] = 1
        buffers["sample_enabled"][0] = 1
        obs = forwards["decode1"].observe()
        emitted.append(int(obs["target.logits"][0].argmax().item()))
    return emitted


def test_ergo_dspark_single_rank_parity(monkeypatch, tmp_path):
    from hyperflare_recipes.recipes.ergo.bootstrap import PreparationConfig, prepare
    from hyperflare_recipes.recipes.ergo.recipe import ErgoParameters
    from ignition import runtime_patches
    from ignition.parameters import SpeculationParameters

    runtime_patches.apply()
    _stub_frontend(monkeypatch)
    snapshot = tmp_path / "ergo-mxfp4"
    _build_parity_checkpoint(snapshot, "mxfp4")
    draft_snapshot = create_synthetic_dspark_checkpoint(tmp_path / "ergo-dspark", snapshot)

    params = ErgoParameters(
        max_concurrency=2,
        max_concurrency_limit=2,
        prefill_chunk=128,
        speculation=SpeculationParameters(
            draft_tokens=4,
            max_draft_tokens=4,
            token_capacity=32,
            packed_verification=True,
            graph_budget=16,
            mtp_only=False,
        ),
        compiled_forwards=False,
        autotune_effort="off",
    )
    config = PreparationConfig(
        parameters=params,
        device=0,
        context=512,
        snapshot_budget_bytes=16 << 20,
        draft_checkpoint=str(draft_snapshot),
    )
    prepared = prepare(snapshot, config)
    try:
        torch.manual_seed(7)
        prompt = torch.randint(12, 1000, (128,), dtype=torch.int64)
        first_token, got_draft_logits, spec_emitted = _run_dspark_draft_and_greedy_rounds(prepared, prompt, rounds=3)

        ref = dspark_reference_forward(
            snapshot,
            draft_snapshot,
            prompt,
            [first_token, 4, 4, 4],
            device="cuda",
        )
        ref_draft_logits = ref["base_logits"].float().cpu()
        for pos in range(4):
            cos = torch.nn.functional.cosine_similarity(got_draft_logits[pos], ref_draft_logits[pos], dim=0).item()
            assert cos > 0.99, f"single-rank DSpark draft pos {pos} cosine {cos}"

        plain_emitted = _run_plain_greedy_decode(prepared, prompt, len(spec_emitted))
        assert spec_emitted == plain_emitted, f"speculative {spec_emitted} != plain {plain_emitted}"
    finally:
        prepared.close()


def _tp2_dspark_worker(
    rank: int,
    snapshot_str: str,
    draft_str: str,
    rendezvous: str,
    prompt_list: list[int],
    out_path: str,
    quantize_draft: bool = False,
    expert_parallel: bool = False,
):
    from datetime import timedelta
    from pathlib import Path

    import torch.distributed as dist

    import hyperflare_recipes.recipes.ergo.bootstrap as ergo_bootstrap
    from hyperflare_recipes.parameters import (
        DraftQuantizationParameters,
        ExpertParallelParameters,
        ExpertScaleCompressionParameters,
    )
    from hyperflare_recipes.recipes.ergo.bootstrap import PreparationConfig, prepare_rank
    from hyperflare_recipes.recipes.ergo.recipe import ErgoParameters
    from ignition.parameters import SpeculationParameters

    ergo_bootstrap.runtime_assets = lambda _snapshot: {
        "tokenizer": {"path": "synthetic", "sha256": "0" * 64},
        "chat_template": {"text": "", "sha256": "0" * 64},
    }
    ergo_bootstrap.prepare_frontend = lambda _snapshot, *, eos_token_ids: {"eos_token_ids": [1, 248]}

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(minutes=5),
    )
    try:
        dq = DraftQuantizationParameters(
            draft_body_quantization="mxfp8" if quantize_draft else None,
            draft_head_quantization=None,
            markov_head_quantization="fp8" if quantize_draft else None,
            draft_head_choices=("mxfp8", "nvfp4"),
            draft_body_choices=("mxfp8",),
            draft_body_methods=(None,),
            markov_head_choices=("fp8",),
        )
        params = ErgoParameters(
            max_concurrency=2,
            max_concurrency_limit=2,
            prefill_chunk=128,
            speculation=SpeculationParameters(
                draft_tokens=4,
                max_draft_tokens=4,
                token_capacity=32,
                packed_verification=True,
                graph_budget=16,
                mtp_only=False,
            ),
            compiled_forwards=quantize_draft,
            autotune_effort="off",
            expert_parallel=ExpertParallelParameters(enabled=expert_parallel),
            expert_scale_compression=ExpertScaleCompressionParameters(
                encoding="csf" if quantize_draft else None
            ),
            draft_quantization=dq,
        )
        config = PreparationConfig(
            parameters=params,
            devices=(0, 1),
            context=512,
            snapshot_budget_bytes=16 << 20,
            draft_checkpoint=draft_str,
        )
        prepared = prepare_rank(Path(snapshot_str), config, rank=rank, group=dist.group.WORLD)
        try:
            prompt = torch.tensor(prompt_list, dtype=torch.int64)
            first_token, local_draft_logits, spec_emitted = _run_dspark_draft_and_greedy_rounds(
                prepared, prompt, rounds=3
            )
            plain_emitted = _run_plain_greedy_decode(prepared, prompt, len(spec_emitted))
            torch.cuda.synchronize()
            torch.save(
                {
                    "first_token": first_token,
                    "local_draft_logits": local_draft_logits,
                    "spec_emitted": spec_emitted,
                    "plain_emitted": plain_emitted,
                },
                f"{out_path}.rank{rank}",
            )
        finally:
            prepared.close()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_TP_CUDA_TESTS") != "1",
    reason="requires FLARE_RUN_TP_CUDA_TESTS=1 and at least two assigned GPUs in CUDA_VISIBLE_DEVICES",
)
@pytest.mark.parametrize("quantize_draft", [False, True])
@pytest.mark.parametrize("expert_parallel", [False, True])
def test_ergo_dspark_tp2_parity(tmp_path, quantize_draft, expert_parallel):
    import torch.multiprocessing as mp

    _ensure_tests_on_pythonpath()
    tag = f"q{int(quantize_draft)}-ep{int(expert_parallel)}"
    snapshot = tmp_path / f"ergo-tp2-mxfp4-{tag}"
    _build_parity_checkpoint(snapshot, "mxfp4")
    draft_snapshot = create_synthetic_dspark_checkpoint(
        tmp_path / f"ergo-tp2-dspark-{tag}", snapshot
    )

    torch.manual_seed(11)
    prompt = torch.randint(12, 1000, (128,), dtype=torch.int64)

    rendezvous = f"file://{tmp_path / f'rendezvous-dspark-{tag}'}"
    out_path = str(tmp_path / f"tp2-dspark-{tag}.pt")
    mp.spawn(
        _tp2_dspark_worker,
        args=(
            str(snapshot),
            str(draft_snapshot),
            rendezvous,
            prompt.tolist(),
            out_path,
            quantize_draft,
            expert_parallel,
        ),
        nprocs=2,
        join=True,
    )

    r0 = torch.load(f"{out_path}.rank0", weights_only=True)
    r1 = torch.load(f"{out_path}.rank1", weights_only=True)
    assert r0["first_token"] == r1["first_token"]
    assert r0["spec_emitted"] == r1["spec_emitted"]
    assert r0["spec_emitted"] == r0["plain_emitted"]
    torch.testing.assert_close(r0["local_draft_logits"], r1["local_draft_logits"], rtol=1e-4, atol=1e-4)

    gathered_draft_logits = r0["local_draft_logits"]
    ref = dspark_reference_forward(
        snapshot,
        draft_snapshot,
        prompt,
        [r0["first_token"], 4, 4, 4],
        device="cuda",
    )
    ref_draft_logits = ref["base_logits"].float().cpu()
    min_cos = 0.985 if quantize_draft else 0.99
    for pos in range(4):
        cos = torch.nn.functional.cosine_similarity(gathered_draft_logits[pos], ref_draft_logits[pos], dim=0).item()
        assert cos > min_cos, f"TP2 DSpark draft pos {pos} cosine {cos}"


def _tp2_pipelined_worker(
    rank: int,
    snapshot_str: str,
    rendezvous: str,
    prompt_list: list[int],
    out_path: str,
    expert_parallel: bool = False,
):
    from datetime import timedelta
    from pathlib import Path

    import torch.distributed as dist

    import hyperflare_recipes.recipes.ergo.bootstrap as ergo_bootstrap
    from hyperflare_recipes.parameters import ExpertParallelParameters, ExpertScaleCompressionParameters
    from hyperflare_recipes.recipes.ergo.bootstrap import PreparationConfig, prepare_rank
    from hyperflare_recipes.recipes.ergo.recipe import ErgoParameters

    ergo_bootstrap.runtime_assets = lambda _snapshot: {
        "tokenizer": {"path": "synthetic", "sha256": "0" * 64},
        "chat_template": {"text": "", "sha256": "0" * 64},
    }
    ergo_bootstrap.prepare_frontend = lambda _snapshot, *, eos_token_ids: {"eos_token_ids": [1, 248]}
    orig_dma = ergo_bootstrap.create_dma_all_reduce_runtime

    def _chunked_dma(group, device, *, max_tokens, hidden_size, **kwargs):
        return orig_dma(
            group,
            device,
            max_tokens=min(max_tokens, 64),
            hidden_size=hidden_size,
            **kwargs,
        )

    ergo_bootstrap.create_dma_all_reduce_runtime = _chunked_dma

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(minutes=5),
    )
    try:
        params = ErgoParameters(
            max_concurrency=2,
            max_concurrency_limit=2,
            prefill_chunk=128,
            compiled_forwards=False,
            autotune_effort="off",
            expert_parallel=ExpertParallelParameters(enabled=expert_parallel),
            expert_scale_compression=ExpertScaleCompressionParameters(encoding="csf"),
        )
        config = PreparationConfig(
            parameters=params,
            devices=(0, 1),
            context=256,
            snapshot_budget_bytes=16 << 20,
        )
        prepared = prepare_rank(Path(snapshot_str), config, rank=rank, group=dist.group.WORLD)
        try:
            forwards = next(r for r in prepared.resources if isinstance(r, dict) and "prefill128" in r)
            decoder = forwards["prefill128"].decoder
            pipelined_layers = [
                layer.index
                for layer in decoder.layers
                if layer.is_moe and getattr(layer.feed_forward, "pipelined", False)
            ]
            if expert_parallel:
                assert pipelined_layers, "expected chunked prefill128 EP MoE layers to enable pipelining"
            else:
                assert pipelined_layers == [], "pipelining is EP-only and must stay disabled on Pure-TP"
            assert all(
                layer.feed_forward.expert_parallel is expert_parallel
                for layer in decoder.layers
                if layer.is_moe
            )

            from ignition.components.sampling import AdmissionBuffers, RequestAdmission

            prompt = torch.tensor(prompt_list, dtype=torch.int64)
            admission = next(r for r in prepared.resources if isinstance(r, AdmissionBuffers))
            buffers = prepared.buffers
            live = len(prompt)
            buffers["request_state_rows"].zero_()
            buffers["request_state_rows"][0, 0] = 1
            buffers["row_slot_ids"].fill_(-1)
            buffers["row_slot_ids"][0] = 0
            buffers["row_generations"].zero_()
            buffers["row_generations"][0] = 1
            buffers["live_rows"].fill_(1)
            buffers["page_tables"].fill_(-1)
            buffers["page_tables"][0, :2] = torch.arange(2, dtype=torch.int32, device=buffers["page_tables"].device)
            req = RequestAdmission(
                generation=1,
                max_new_tokens=32,
                temperature=1.0,
                top_p=1.0,
                top_k=-1,
                min_p=0.0,
                repetition_penalty=1.0,
                presence_penalty=0.0,
                frequency_penalty=0.0,
                seed=0,
                eos_token_ids=(1,),
            )
            admission.stage(0, 0, req, prompt.tolist())
            buffers["admission_count"].fill_(1)
            buffers["state_request_slots"][0] = 0
            buffers["state_source_slots"][0] = -1
            buffers["state_destination_slots"][0] = 1
            buffers["state_operation"][0] = 1
            buffers["state_expected_consumed"][0] = 0
            buffers["state_num_ops"].fill_(1)
            forwards["init1"]()

            buffers["token_ids"][:128].zero_()
            buffers["token_ids"][:live].copy_(prompt.to(torch.int64))
            buffers["query_lengths"].zero_()
            buffers["query_lengths"][0] = live
            buffers["sample_enabled"].zero_()
            buffers["sample_enabled"][0] = 1
            prefill_obs = forwards["prefill128"].observe()
            logits = prefill_obs["target.logits"][0].float().cpu()
            torch.cuda.synchronize()
            if rank == 0:
                torch.save({"prefill": logits, "pipelined_layers": pipelined_layers}, out_path)
        finally:
            prepared.close()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_TP_CUDA_TESTS") != "1",
    reason="requires FLARE_RUN_TP_CUDA_TESTS=1 and at least two assigned GPUs in CUDA_VISIBLE_DEVICES",
)
@pytest.mark.parametrize("expert_parallel", [False, True])
def test_ergo_tp2_pipelined_prefill_parity(tmp_path, expert_parallel):
    """Chunked MoE || PCIe DmaAllReduce prefill pipelining matches reference on partial-chunk prompts."""
    import torch.multiprocessing as mp

    _ensure_tests_on_pythonpath()
    tag = f"ep{int(expert_parallel)}"
    snapshot = tmp_path / f"ergo-tp2-pipelined-csf-{tag}"
    _build_parity_checkpoint(snapshot, "mxfp4")

    # 100 tokens across 2x64 chunks tests both full chunk 0 (64) and partial chunk 1 (36 live + 28 padded).
    torch.manual_seed(77)
    prompt = torch.randint(12, 1000, (100,), dtype=torch.int64)
    ref_logits = reference_forward(snapshot, prompt, device="cuda").cpu()

    rendezvous = f"file://{tmp_path / f'rendezvous-pipelined-{tag}'}"
    out_path = str(tmp_path / f"tp2-pipelined-{tag}.pt")
    mp.spawn(
        _tp2_pipelined_worker,
        args=(str(snapshot), rendezvous, prompt.tolist(), out_path, expert_parallel),
        nprocs=2,
        join=True,
    )

    saved = torch.load(out_path, weights_only=True)
    assert saved["pipelined_layers"] == ([1, 2, 3] if expert_parallel else [])
    cos = torch.nn.functional.cosine_similarity(saved["prefill"], ref_logits[-1].float(), dim=0).item()
    assert cos > 0.995, f"TP2 pipelined prefill cosine {cos}"


def test_ergo_chunked_moe_prefill_parity(monkeypatch, tmp_path):
    """Verify chunked MoE (>512 tokens) with partial live rows and incremental DSpark fc projection."""
    from hyperflare_recipes.recipes.ergo.bootstrap import PreparationConfig, prepare
    from hyperflare_recipes.recipes.ergo.recipe import ErgoParameters
    from ignition import runtime_patches
    from ignition.parameters import SpeculationParameters

    runtime_patches.apply()
    _stub_frontend(monkeypatch)
    snapshot = tmp_path / "ergo-chunked-mxfp4"
    _build_parity_checkpoint(snapshot, "mxfp4")
    draft_snapshot = create_synthetic_dspark_checkpoint(tmp_path / "ergo-chunked-dspark", snapshot)

    params = ErgoParameters(
        max_concurrency=2,
        max_concurrency_limit=2,
        prefill_chunk=1024,
        speculation=SpeculationParameters(
            draft_tokens=4,
            max_draft_tokens=4,
            token_capacity=32,
            packed_verification=True,
            graph_budget=16,
        ),
        compiled_forwards=True,
        autotune_effort="off",
    )
    config = PreparationConfig(
        parameters=params,
        device=0,
        context=1024,
        kernel_cache=str(tmp_path / "kernels"),
        snapshot_budget_bytes=16 << 20,
        draft_checkpoint=str(draft_snapshot),
    )
    prepared = prepare(snapshot, config)
    try:
        from ignition.components.sampling import AdmissionBuffers, RequestAdmission

        forwards = next(r for r in prepared.resources if isinstance(r, dict) and "prefill1024" in r)
        admission = next(r for r in prepared.resources if isinstance(r, AdmissionBuffers))
        buffers = prepared.buffers
        device = buffers["page_tables"].device
        # 600 tokens crosses the 512-token MoE chunk boundary while leaving 424 inactive tail tokens.
        torch.manual_seed(19)
        prompt = torch.randint(12, 1000, (600,), dtype=torch.int64)
        buffers["request_state_rows"].zero_()
        buffers["request_state_rows"][0, 0] = 1
        buffers["row_slot_ids"].fill_(-1)
        buffers["row_slot_ids"][0] = 0
        buffers["row_generations"].zero_()
        buffers["row_generations"][0] = 1
        buffers["live_rows"].fill_(1)
        buffers["page_tables"].fill_(-1)
        buffers["page_tables"][0, :8] = torch.arange(8, dtype=torch.int32, device=device)
        req = RequestAdmission(
            generation=1,
            max_new_tokens=16,
            temperature=1.0,
            top_p=1.0,
            top_k=1,
            min_p=0.0,
            repetition_penalty=1.0,
            presence_penalty=0.0,
            frequency_penalty=0.0,
            seed=0,
            eos_token_ids=(1,),
        )
        admission.stage(0, 0, req, prompt.tolist())
        buffers["admission_count"].fill_(1)
        buffers["state_request_slots"][0] = 0
        buffers["state_source_slots"][0] = -1
        buffers["state_destination_slots"][0] = 1
        buffers["state_operation"][0] = 1
        buffers["state_expected_consumed"][0] = 0
        buffers["state_num_ops"].fill_(1)
        forwards["init1"]()

        buffers["query_lengths"].zero_()
        buffers["query_lengths"][0] = 600
        buffers["token_ids"].zero_()
        buffers["token_ids"][:600].copy_(prompt.to(device))
        buffers["sample_enabled"].zero_()
        buffers["sample_enabled"][0] = 1
        prefill_name = "terminal_prefill1024" if "terminal_prefill1024" in forwards else "prefill1024"
        prefill_obs = forwards[prefill_name].observe()
        got_logits = prefill_obs["target.logits"][0].float().cpu()

        ref_logits = reference_forward(snapshot, prompt, device="cuda").float().cpu()[-1]
        cos = torch.nn.functional.cosine_similarity(got_logits, ref_logits, dim=0).item()
        assert cos > 0.995, f"chunked 600-tok prefill1024 cosine {cos}"
    finally:
        prepared.close()
