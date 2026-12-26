# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real-weight parity, rollback, and CUDA-graph verification for Mistral 5 MTP and speculative state."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import threading

import pytest
import torch
import torch.nn.functional as F
from b12x.preparation import PreparationSession, PreparedCall
from b12x.sequence import gdp_decode, short_conv

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.mistral5.config import Mistral5Config
from hyperflare_recipes.recipes.mistral5.mtp import (
    MTP_PAGE_SIZE,
    MTPMetadata,
    MTPPool,
    PreparedMistral5MTP,
)
from hyperflare_recipes.recipes.mistral5.reference import (
    dsa_indexer_ref,
    latent_moe_ref,
    load_raw_checkpoint_prefix,
    mtp_layer_ref,
    mxfp8_linear_ref,
    rms_norm_ref,
    sparse_mqa_layer_ref,
)
from hyperflare_recipes.recipes.mistral5.speculative_state import (
    GDP_CONV_KERNEL_SIZE,
    GDP_CONV_STATE_LEN,
    MAX_VERIFY_WIDTH,
    ConvSpeculativeState,
)
from tests.mistral5._helpers import (
    GDPSpeculativeRecords,
    Mistral5SpeculativeState,
)
from hyperflare_recipes.recipes.mistral5.weights import (
    Mistral5WeightLoader,
    inspect_mistral5_checkpoint,
)

DEFAULT_SNAPSHOT = (
    Path.home()
    / ".cache/huggingface/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview"
    / "snapshots/9cd610c3f4de49ebdaed5ca745acee74757713d6"
)

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an assigned CUDA GPU (FLARE_RUN_CUDA_TESTS=1)",
)


def _snapshot_path() -> Path:
    path = Path(os.environ.get("FLARE_MISTRAL5_SNAPSHOT", str(DEFAULT_SNAPSHOT)))
    if not (path / "params.json").is_file():
        pytest.skip(f"Cached NemoChonk Nano snapshot not present at {path}")
    return path


def _require_cuda() -> torch.device:
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("requires an assigned CUDA GPU (FLARE_RUN_CUDA_TESTS=1)")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    return torch.device("cuda", 0)


@pytest.fixture(scope="module")
def mtp_bundle():
    """Load real NemoChonk Nano MTP weights, embeddings, lm_head, and raw reference tensors once."""
    snap = _snapshot_path()
    device = _require_cuda()
    manifest = inspect_mistral5_checkpoint(snap)
    cfg = manifest.config

    torch.cuda.set_device(device)
    torch.empty((1,), device=device)
    torch.cuda.reset_peak_memory_stats(device)
    mem_before = torch.cuda.memory_allocated(device)
    with Mistral5WeightLoader(
        manifest,
        device,
        shard=TensorParallelShard(0, 1),
        prefixes=("tok_embeddings.", "output.", "mtp_"),
        include_mtp=True,
    ) as loader:
        tok_embeddings = loader.load_embeddings(temporary=True)
        lm_head = loader.load_lm_head(temporary=True)
        mtp_weights = loader.load_mtp(0, prepare_b12x=True, temporary=True)
    mem_after_weights = torch.cuda.memory_allocated(device)

    pool = MTPPool.allocate(num_pages=64, device=device, head_dim=cfg.head_dim)
    mtp = PreparedMistral5MTP(
        cfg,
        mtp_weights,
        tok_embeddings,
        lm_head,
        pool,
        max_batch_size=4,
        max_prefill_tokens=256,
        max_pages_per_seq=64,
    )
    mem_after_prepare = torch.cuda.memory_allocated(device)

    raw_mtp = load_raw_checkpoint_prefix(snap, "mtp_", device=device, strip_prefix=False)
    print(
        f"\n[MTP VRAM] weights={(mem_after_weights - mem_before) / (1024**3):.3f} GiB, "
        f"weights+pool+prepared={(mem_after_prepare - mem_before) / (1024**3):.3f} GiB, "
        f"pool={pool.nbytes / (1024**2):.2f} MiB"
    )
    yield {
        "snap": snap,
        "manifest": manifest,
        "config": cfg,
        "device": device,
        "tok_embeddings": tok_embeddings,
        "lm_head": lm_head,
        "mtp_weights": mtp_weights,
        "pool": pool,
        "mtp": mtp,
        "raw_mtp": raw_mtp,
    }
    mtp.close()


def _synthetic_target_hidden(
    tok_embeddings: torch.Tensor,
    token_ids: torch.Tensor,
    *,
    seed: int,
) -> torch.Tensor:
    """Create realistic post-norm target hidden states correlated with token embeddings."""
    gen = torch.Generator(device=tok_embeddings.device)
    gen.manual_seed(seed)
    emb = tok_embeddings[token_ids].float()
    noise = torch.randn(emb.shape, generator=gen, device=emb.device, dtype=torch.float32) * 0.5
    h = emb + noise
    # Normalize RMS to ~1.0 to mimic post-final-RMSNorm target backbone activations.
    h = h * torch.rsqrt(h.square().mean(dim=-1, keepdim=True) + 1e-5)
    return h.to(torch.bfloat16).contiguous()


def _reference_lm_logits(hidden: torch.Tensor, lm_head: torch.Tensor) -> torch.Tensor:
    return F.linear(hidden.float(), lm_head.float())


# ---------------------------------------------------------------------------
# 1. Short-context prefill and step parity against reference.py:mtp_layer_ref
# ---------------------------------------------------------------------------


@torch.no_grad()
def test_mtp_short_context_prefill_and_step_parity_real_weights(mtp_bundle) -> None:
    cfg: Mistral5Config = mtp_bundle["config"]
    device: torch.device = mtp_bundle["device"]
    tok_embeddings: torch.Tensor = mtp_bundle["tok_embeddings"]
    lm_head: torch.Tensor = mtp_bundle["lm_head"]
    mtp: PreparedMistral5MTP = mtp_bundle["mtp"]
    pool: MTPPool = mtp_bundle["pool"]
    raw_mtp: dict[str, torch.Tensor] = mtp_bundle["raw_mtp"]

    seq_len = 16
    token_ids = torch.tensor(
        [1, 150, 4096, 8192, 12345, 54321, 777, 2048, 99999, 42, 31415, 27182, 1024, 65535, 1337, 8080],
        dtype=torch.int64,
        device=device,
    )
    target_hidden = _synthetic_target_hidden(tok_embeddings, token_ids, seed=202601)
    inputs_embeds = tok_embeddings[token_ids]

    ref_hidden, _ = mtp_layer_ref(inputs_embeds, target_hidden, raw_mtp, cfg, quantize_activation=True)
    ref_logits = _reference_lm_logits(ref_hidden, lm_head)
    ref_top1 = ref_logits.argmax(dim=-1)
    ref_hidden_a16, _ = mtp_layer_ref(inputs_embeds, target_hidden, raw_mtp, cfg, quantize_activation=False)
    ref_logits_a16 = _reference_lm_logits(ref_hidden_a16, lm_head)
    ref_top1_a16 = ref_logits_a16.argmax(dim=-1)

    # Full prefill path (chunked single-sequence forward).
    pool.zero_()
    page_table = torch.tensor([5, 2, 9, 1], dtype=torch.int32, device=device)
    pre_hidden, pre_logits = mtp.prefill(
        token_ids,
        target_hidden,
        page_table=page_table,
        start_position=0,
        cache_only=False,
        compute_logits=True,
    )
    assert pre_hidden is not None and pre_logits is not None
    pre_top1 = pre_logits.argmax(dim=-1)

    cos_pre = F.cosine_similarity(pre_hidden.float().flatten(), ref_hidden.float().flatten(), dim=0).item()
    max_abs_pre = (pre_hidden.float() - ref_hidden.float()).abs().max().item()
    mean_abs_pre = (pre_hidden.float() - ref_hidden.float()).abs().mean().item()
    cos_logits_pre = F.cosine_similarity(pre_logits.float().flatten(), ref_logits.float().flatten(), dim=0).item()
    top1_agree_pre = (pre_top1 == ref_top1).float().mean().item()
    # Any top-1 disagreement must be a genuine near-tie within MXFP8/BF16-atomicAdd logit noise.
    for pos_i in range(seq_len):
        if int(pre_top1[pos_i].item()) != int(ref_top1[pos_i].item()):
            gap = float((ref_logits[pos_i, ref_top1[pos_i]] - ref_logits[pos_i, pre_top1[pos_i]]).item())
            assert gap < 0.2, f"Non-tie top-1 mismatch at pos {pos_i}: ref logit gap={gap:.4f}"
    print(
        f"\n[Short T={seq_len} prefill vs mtp_layer_ref] "
        f"cos={cos_pre:.6f}, max_abs={max_abs_pre:.5f}, mean_abs={mean_abs_pre:.5f}, "
        f"logit_cos={cos_logits_pre:.6f}, top1={top1_agree_pre:.3f}"
    )
    assert cos_pre > 0.9995, f"Short prefill hidden cosine too low: {cos_pre}"
    assert cos_logits_pre > 0.9995, f"Short prefill logit cosine too low: {cos_logits_pre}"
    assert mean_abs_pre < 0.05, f"Short prefill hidden mean_abs too high: {mean_abs_pre}"
    assert top1_agree_pre >= 0.93, f"Short prefill top-1 agreement too low: {top1_agree_pre}"

    # Serial single-token decode step path must match both reference and prefill.
    pool.zero_()
    step_hiddens = []
    step_logits_list = []
    step_tokens = []
    pt_2d = page_table.unsqueeze(0)
    for pos in range(seq_len):
        meta = MTPMetadata.for_decode_batch(
            torch.tensor([pos], dtype=torch.int64, device=device),
            pt_2d,
        )
        h_step, logits_step, tok_step = mtp.step(
            token_ids[pos : pos + 1],
            target_hidden[pos : pos + 1],
            meta,
            compute_logits=True,
        )
        assert logits_step is not None and tok_step is not None
        step_hiddens.append(h_step.clone())
        step_logits_list.append(logits_step.clone())
        step_tokens.append(tok_step.clone())

    step_hidden = torch.cat(step_hiddens, dim=0)
    step_logits = torch.cat(step_logits_list, dim=0)
    step_top1 = torch.cat(step_tokens, dim=0)
    cos_step_ref = F.cosine_similarity(step_hidden.float().flatten(), ref_hidden_a16.float().flatten(), dim=0).item()
    cos_step_pre = F.cosine_similarity(step_hidden.float().flatten(), pre_hidden.float().flatten(), dim=0).item()
    cos_step_logits = F.cosine_similarity(step_logits.float().flatten(), pre_logits.float().flatten(), dim=0).item()
    cos_ref_cross = F.cosine_similarity(ref_hidden_a16.float().flatten(), ref_hidden.float().flatten(), dim=0).item()
    cos_ref_logits_cross = F.cosine_similarity(
        ref_logits_a16.float().flatten(), ref_logits.float().flatten(), dim=0
    ).item()
    max_abs_step_pre = (step_hidden.float() - pre_hidden.float()).abs().max().item()
    top1_step_ref = (step_top1 == ref_top1_a16).float().mean().item()
    for pos_i in range(seq_len):
        if int(step_top1[pos_i].item()) != int(ref_top1_a16[pos_i].item()):
            gap = float((ref_logits_a16[pos_i, ref_top1_a16[pos_i]] - ref_logits_a16[pos_i, step_top1[pos_i]]).item())
            assert gap < 0.2, f"Step non-tie top-1 mismatch at pos {pos_i}: ref logit gap={gap:.4f}"
    print(
        f"[Short T={seq_len} step vs ref_a16/prefill] "
        f"cos_ref_a16={cos_step_ref:.6f}, cos_prefill={cos_step_pre:.6f} (ref={cos_ref_cross:.6f}), "
        f"logit_cos_prefill={cos_step_logits:.6f} (ref={cos_ref_logits_cross:.6f}), "
        f"max_abs_step_prefill={max_abs_step_pre:.5f}, top1_ref_a16={top1_step_ref:.3f}"
    )
    assert cos_step_ref > 0.9995
    assert cos_step_pre >= cos_ref_cross - 0.001, (
        f"Step (A16) vs prefill (quantized) hidden cosine {cos_step_pre:.6f} trailed reference {cos_ref_cross:.6f}"
    )
    assert cos_step_logits >= cos_ref_logits_cross - 0.001, (
        f"Step (A16) vs prefill (quantized) logit cosine {cos_step_logits:.6f} "
        f"trailed reference {cos_ref_logits_cross:.6f}"
    )
    assert top1_step_ref >= 0.93


# ---------------------------------------------------------------------------
# 2. Sparse long-context (> 2048) parity with real DSA top-2048 pruning
# ---------------------------------------------------------------------------


@torch.no_grad()
def test_mtp_sparse_long_context_over_2048_parity_real_weights(mtp_bundle) -> None:
    cfg: Mistral5Config = mtp_bundle["config"]
    device: torch.device = mtp_bundle["device"]
    tok_embeddings: torch.Tensor = mtp_bundle["tok_embeddings"]
    lm_head: torch.Tensor = mtp_bundle["lm_head"]
    mtp: PreparedMistral5MTP = mtp_bundle["mtp"]
    pool: MTPPool = mtp_bundle["pool"]
    raw_mtp: dict[str, torch.Tensor] = mtp_bundle["raw_mtp"]

    assert cfg.mtp is not None
    mtp_dsa = cfg.mtp.dsa if cfg.mtp.dsa is not None else cfg.dsa
    seq_len = 2304  # 36 full pages, strictly > topk=2048 so DSA must prune 256 tokens.
    eval_tail = 4
    prefix_len = seq_len - eval_tail

    gen = torch.Generator(device=device)
    gen.manual_seed(202602)
    token_ids = torch.randint(10, cfg.vocab_size - 10, (seq_len,), generator=gen, device=device, dtype=torch.int64)
    target_hidden = _synthetic_target_hidden(tok_embeddings, token_ids, seed=202603)

    # Shuffled physical page table to verify non-contiguous paged addressing.
    num_pages_needed = seq_len // MTP_PAGE_SIZE
    perm = torch.randperm(pool.num_pages, generator=gen, device=device)[:num_pages_needed].to(torch.int32)

    pool.zero_()
    mtp.absorb(token_ids[:prefix_len], target_hidden[:prefix_len], page_table=perm, start_position=0)

    actual_hiddens = []
    actual_top1 = []
    actual_selected = []
    pt_2d = perm.unsqueeze(0)
    for pos in range(prefix_len, seq_len):
        meta = MTPMetadata.for_decode_batch(
            torch.tensor([pos], dtype=torch.int64, device=device),
            pt_2d,
        )
        h_step, _logits_step, tok_step = mtp.step(
            token_ids[pos : pos + 1],
            target_hidden[pos : pos + 1],
            meta,
            compute_logits=True,
        )
        assert tok_step is not None
        actual_hiddens.append(h_step.clone())
        actual_top1.append(tok_step.clone())
        actual_selected.append(mtp._decode.selected_positions[0].clone())
    actual_hidden = torch.cat(actual_hiddens, dim=0)
    actual_tokens = torch.cat(actual_top1, dim=0)

    # Exact hybrid reference matching auto mode: prefix absorbed in M=256 (quantized)
    # and trailing 4 decode queries stepped in M=4 (A16).
    inputs_embeds = tok_embeddings[token_ids]
    e_in = rms_norm_ref(inputs_embeds, raw_mtp["mtp_norm_e.weight"], eps=cfg.norm_eps)
    h_in = rms_norm_ref(target_hidden, raw_mtp["mtp_norm_h.weight"], eps=cfg.norm_eps)
    fused_cat = torch.cat((e_in, h_in), dim=-1)
    x_prefix = mxfp8_linear_ref(
        fused_cat[:prefix_len],
        raw_mtp["mtp_linear.weight"],
        raw_mtp.get("mtp_linear.qscale_weight"),
        quantize_activation=True,
    )
    x_tail = mxfp8_linear_ref(
        fused_cat[prefix_len:],
        raw_mtp["mtp_linear.weight"],
        raw_mtp.get("mtp_linear.qscale_weight"),
        quantize_activation=False,
    )
    x_all = torch.cat((x_prefix, x_tail), dim=0)
    prefix = "mtp_layers.0."
    layer_w = {k.removeprefix(prefix): v for k, v in raw_mtp.items() if k.startswith(prefix)}
    normed_attn = rms_norm_ref(x_all, layer_w["attention_norm.weight"], eps=cfg.norm_eps)
    attn_sub = {k.removeprefix("attention."): v for k, v in layer_w.items() if k.startswith("attention.")}
    idx_sub = {k.removeprefix("indexer."): v for k, v in attn_sub.items() if k.startswith("indexer.")}

    ref_topk_all, _ = dsa_indexer_ref(normed_attn, idx_sub, mtp_dsa, quantize_activation=False)
    # Full-context BF16 K/V (fp8_kv_cache=False on MTP).
    q_tail = mxfp8_linear_ref(
        normed_attn[prefix_len:], attn_sub["wq.weight"], attn_sub.get("wq.qscale_weight"), quantize_activation=False
    ).view(eval_tail, cfg.n_heads, cfg.head_dim)
    k_prefix = mxfp8_linear_ref(
        normed_attn[:prefix_len], attn_sub["wk.weight"], attn_sub.get("wk.qscale_weight"), quantize_activation=True
    ).view(prefix_len, cfg.head_dim)
    k_tail = mxfp8_linear_ref(
        normed_attn[prefix_len:], attn_sub["wk.weight"], attn_sub.get("wk.qscale_weight"), quantize_activation=False
    ).view(eval_tail, cfg.head_dim)
    k_all = torch.cat((k_prefix, k_tail), dim=0)
    v_prefix = mxfp8_linear_ref(
        normed_attn[:prefix_len], attn_sub["wv.weight"], attn_sub.get("wv.qscale_weight"), quantize_activation=True
    ).view(prefix_len, cfg.head_dim)
    v_tail = mxfp8_linear_ref(
        normed_attn[prefix_len:], attn_sub["wv.weight"], attn_sub.get("wv.qscale_weight"), quantize_activation=False
    ).view(eval_tail, cfg.head_dim)
    v_all = torch.cat((v_prefix, v_tail), dim=0)

    scale = cfg.head_dim**-0.5
    attn_tail = torch.empty((eval_tail, cfg.n_heads, cfg.head_dim), dtype=torch.float32, device=device)
    overlaps = []
    for i in range(eval_tail):
        t = prefix_len + i
        ref_sel = ref_topk_all[t]
        ref_set = set(ref_sel[ref_sel >= 0].tolist())
        act_set = set(actual_selected[i][actual_selected[i] >= 0].tolist())
        assert len(act_set) == mtp_dsa.topk, f"Expected {mtp_dsa.topk} unique selected positions, got {len(act_set)}"
        assert max(act_set) <= t, "Causal violation in DSA selected positions"
        overlaps.append(len(ref_set & act_set) / mtp_dsa.topk)

        sel_idx = ref_sel[ref_sel >= 0].long()
        scores = torch.matmul(q_tail[i].float(), k_all[sel_idx].float().transpose(0, 1)) * scale
        probs = torch.softmax(scores, dim=-1)
        attn_tail[i] = torch.matmul(probs, v_all[sel_idx].float())

    attn_out_ref = mxfp8_linear_ref(
        attn_tail.reshape(eval_tail, cfg.n_heads * cfg.head_dim).to(torch.bfloat16),
        attn_sub["wo.weight"],
        attn_sub.get("wo.qscale_weight"),
        quantize_activation=False,
    )
    residual_tail = (x_all[prefix_len:].float() + attn_out_ref.float()).to(torch.bfloat16)
    normed_ffn_tail = rms_norm_ref(residual_tail, layer_w["ffn_norm.weight"], eps=cfg.norm_eps)
    routed_in_tail = rms_norm_ref(x_all[prefix_len:], layer_w["shortcut_moe_pre_norm.weight"], eps=cfg.norm_eps)
    routed_out, shared_out = latent_moe_ref(
        normed_ffn_tail,
        routed_in_tail,
        layer_w,
        cfg.moe,
        clamp_scale=cfg.squared_relu_tanh_clamp_scale,
        norm_eps=cfg.norm_eps,
        quantize_activation=False,
    )
    ffn_out = (routed_out.float() + shared_out.float()).to(torch.bfloat16)
    residual_tail = (residual_tail.float() + ffn_out.float()).to(torch.bfloat16)
    ref_hidden_tail = rms_norm_ref(residual_tail, raw_mtp["mtp_norm.weight"], eps=cfg.norm_eps)
    ref_tokens_tail = _reference_lm_logits(ref_hidden_tail, lm_head).argmax(dim=-1)

    cos = F.cosine_similarity(actual_hidden.float().flatten(), ref_hidden_tail.float().flatten(), dim=0).item()
    max_abs = (actual_hidden.float() - ref_hidden_tail.float()).abs().max().item()
    min_overlap = min(overlaps)
    top1_agree = (actual_tokens == ref_tokens_tail).float().mean().item()
    print(
        f"\n[Sparse Long T={seq_len} (>2048) vs ref] "
        f"DSA_topk_overlap={min_overlap:.4f}, cos={cos:.6f}, max_abs={max_abs:.5f}, top1={top1_agree:.3f}"
    )
    assert min_overlap > 0.99, f"DSA top-2048 selection overlap too low: {min_overlap}"
    assert cos > 0.999, f"Long sparse hidden cosine too low: {cos}"
    assert top1_agree == 1.0, f"Long sparse top-1 mismatch: {actual_tokens.tolist()} vs {ref_tokens_tail.tolist()}"


# ---------------------------------------------------------------------------
# 3. Depth-3 rollout parity & cache absorption consistency across k in 1..4
# ---------------------------------------------------------------------------


@torch.no_grad()
def test_mtp_depth3_rollout_and_cache_absorption_consistency_real_weights(mtp_bundle) -> None:
    cfg: Mistral5Config = mtp_bundle["config"]
    device: torch.device = mtp_bundle["device"]
    tok_embeddings: torch.Tensor = mtp_bundle["tok_embeddings"]
    lm_head: torch.Tensor = mtp_bundle["lm_head"]
    mtp: PreparedMistral5MTP = mtp_bundle["mtp"]
    pool: MTPPool = mtp_bundle["pool"]
    raw_mtp: dict[str, torch.Tensor] = mtp_bundle["raw_mtp"]

    prefix_len = 12
    prompt_tokens = torch.tensor(
        [1, 300, 900, 1200, 4500, 7800, 11000, 15000, 22000, 33000, 44000, 55000, 66000],
        dtype=torch.int64,
        device=device,
    )
    prompt_hiddens = _synthetic_target_hidden(tok_embeddings, prompt_tokens, seed=202604)
    # Prompt MTP pairs are (t_1..t_{L-1}, h_0..h_{L-2}) at positions 0..L-2,
    # followed by rollout step 0 at position L-1 with (t_L, h_{L-1}).
    page_table = torch.tensor([[3, 7, 11, 15]], dtype=torch.int32, device=device)

    pool.zero_()
    mtp.absorb(
        prompt_tokens[1:prefix_len],
        prompt_hiddens[: prefix_len - 1],
        page_table=page_table[0],
        start_position=0,
    )

    step0_tok = prompt_tokens[prefix_len : prefix_len + 1]
    step0_hid = prompt_hiddens[prefix_len - 1 : prefix_len]
    start_pos = torch.tensor([prefix_len - 1], dtype=torch.int64, device=device)
    rollout_logits = torch.empty((1, 3, cfg.vocab_size), dtype=torch.float32, device=device)

    out = mtp.rollout(
        step0_tok,
        step0_hid,
        positions=start_pos,
        page_table=page_table,
        depth=3,
        out_logits=rollout_logits,
    )

    # Reference depth-3 autoregressive chain matching A16 decode rollout.
    seq_toks = list(prompt_tokens[1 : prefix_len + 1].tolist())
    seq_hids = [prompt_hiddens[i] for i in range(prefix_len)]
    ref_draft_tokens = []
    ref_draft_hiddens = []
    for d in range(3):
        t_tensor = torch.tensor(seq_toks, dtype=torch.int64, device=device)
        h_tensor = torch.stack(seq_hids, dim=0)
        h_ref_all, _ = mtp_layer_ref(tok_embeddings[t_tensor], h_tensor, raw_mtp, cfg, quantize_activation=False)
        h_last = h_ref_all[-1]
        draft_tok = int(_reference_lm_logits(h_last.unsqueeze(0), lm_head).argmax(dim=-1).item())
        ref_draft_tokens.append(draft_tok)
        ref_draft_hiddens.append(h_last)
        seq_toks.append(draft_tok)
        seq_hids.append(h_last)

    ref_draft_tensor = torch.tensor([ref_draft_tokens], dtype=torch.int64, device=device)
    ref_hid_tensor = torch.stack(ref_draft_hiddens, dim=0).unsqueeze(0)
    step_cos = [
        F.cosine_similarity(out.hidden_states[0, d].float(), ref_hid_tensor[0, d].float(), dim=0).item()
        for d in range(3)
    ]
    cos_rollout = F.cosine_similarity(
        out.hidden_states.float().flatten(), ref_hid_tensor.float().flatten(), dim=0
    ).item()
    print(
        f"\n[Depth-3 Rollout vs mtp_layer_ref] "
        f"actual_tokens={out.draft_tokens[0].tolist()}, ref_tokens={ref_draft_tokens}, "
        f"step_cos={[round(c, 6) for c in step_cos]}, overall_cos={cos_rollout:.6f}"
    )
    assert step_cos[0] > 0.9985
    assert cos_rollout > 0.995
    assert torch.equal(out.draft_tokens, ref_draft_tensor)

    # Cache absorption consistency after rollout + target verify accepting k in (1, 2, 3, 4).
    # Simulate target verifying [t_L, d0, d1, d2] with true target hiddens h_L..h_{L+3}.
    verify_tokens = torch.cat((step0_tok, out.draft_tokens[0]), dim=0)  # [4]
    true_verify_hiddens = _synthetic_target_hidden(tok_embeddings, verify_tokens, seed=202605)
    bonus_next_tok = torch.tensor([98765], dtype=torch.int64, device=device)

    for accepted_k in (1, 2, 3, 4):
        # Path A: Rollout (dirties positions L and L+1 with draft-derived KV/index),
        # then align/absorb the (accepted_k - 1) accepted draft pairs (d_j, h_{L+j})
        # at positions L .. L + k - 2, then step (bonus_next_tok, h_{L+k-1}) at L + k - 1.
        pool.zero_()
        mtp.absorb(
            prompt_tokens[1:prefix_len],
            prompt_hiddens[: prefix_len - 1],
            page_table=page_table[0],
            start_position=0,
        )
        mtp.rollout(step0_tok, step0_hid, positions=start_pos, page_table=page_table, depth=3)

        num_to_absorb = accepted_k - 1
        absorb_toks = torch.zeros((1, 3), dtype=torch.int64, device=device)
        absorb_hids = torch.zeros((1, 3, cfg.dim), dtype=torch.bfloat16, device=device)
        if num_to_absorb > 0:
            absorb_toks[0, :num_to_absorb].copy_(verify_tokens[1 : 1 + num_to_absorb])
            absorb_hids[0, :num_to_absorb].copy_(true_verify_hiddens[:num_to_absorb])
        mtp.absorb_batch(
            absorb_toks,
            absorb_hids,
            start_positions=torch.tensor([prefix_len], dtype=torch.int64, device=device),
            counts=torch.tensor([num_to_absorb], dtype=torch.int32, device=device),
            page_tables=page_table,
        )

        next_pos = prefix_len - 1 + accepted_k
        meta_next = MTPMetadata.for_decode_batch(
            torch.tensor([next_pos], dtype=torch.int64, device=device),
            page_table,
        )
        h_aligned, logits_aligned, tok_aligned = mtp.step(
            bonus_next_tok,
            true_verify_hiddens[accepted_k - 1 : accepted_k],
            meta_next,
            compute_logits=True,
        )
        assert logits_aligned is not None and tok_aligned is not None
        h_aligned = h_aligned.clone()
        logits_aligned = logits_aligned.clone()
        tok_aligned = tok_aligned.clone()
        # Snapshot aligned KV and DSA index cache entries at all valid logical positions 0..next_pos.
        p0 = int(page_table[0, 0].item())
        kv_k_aligned = pool.key_cache[p0, : next_pos + 1].clone()
        kv_v_aligned = pool.value_cache[p0, : next_pos + 1].clone()
        idx_fp8_aligned = pool.index_k_cache[p0, : (next_pos + 1) * 128].clone()
        idx_scale_aligned = pool.index_k_cache[p0, 64 * 128 : 64 * 128 + (next_pos + 1) * 4].clone()

        # Path B: Clean serial single-token stepping from scratch with only true (token, target_hidden) pairs.
        pool.zero_()
        true_tok_seq = torch.cat(
            (prompt_tokens[1 : prefix_len + 1], verify_tokens[1:accepted_k], bonus_next_tok), dim=0
        )
        true_hid_seq = torch.cat(
            (prompt_hiddens[:prefix_len], true_verify_hiddens[:accepted_k]), dim=0
        )
        assert true_tok_seq.shape[0] == next_pos + 1
        for pos in range(next_pos + 1):
            meta_s = MTPMetadata.for_decode_batch(
                torch.tensor([pos], dtype=torch.int64, device=device),
                page_table,
            )
            h_ser, logits_ser, tok_ser = mtp.step(
                true_tok_seq[pos : pos + 1],
                true_hid_seq[pos : pos + 1],
                meta_s,
                compute_logits=True,
            )
        assert logits_ser is not None and tok_ser is not None
        # KV and DSA index caches across all valid positions 0..next_pos match closely across
        # M=256 (quantized) bulk absorb and M=4 (A16) serial step paths.
        kv_k_cos = F.cosine_similarity(kv_k_aligned.float().flatten(), pool.key_cache[p0, : next_pos + 1].float().flatten(), dim=0).item()
        kv_v_cos = F.cosine_similarity(kv_v_aligned.float().flatten(), pool.value_cache[p0, : next_pos + 1].float().flatten(), dim=0).item()
        idx_a_fp8 = idx_fp8_aligned.view(torch.float8_e4m3fn).view(next_pos + 1, 128).float()
        idx_a_scale = idx_scale_aligned.view(torch.float32).view(next_pos + 1, 1)
        idx_b_fp8 = pool.index_k_cache[p0, : (next_pos + 1) * 128].view(torch.float8_e4m3fn).view(next_pos + 1, 128).float()
        idx_b_scale = pool.index_k_cache[p0, 64 * 128 : 64 * 128 + (next_pos + 1) * 4].view(torch.float32).view(next_pos + 1, 1)
        idx_cos = F.cosine_similarity((idx_a_fp8 * idx_a_scale).flatten(), (idx_b_fp8 * idx_b_scale).flatten(), dim=0).item()
        cos_h = F.cosine_similarity(h_aligned.float().flatten(), h_ser.float().flatten(), dim=0).item()
        cos_l = F.cosine_similarity(logits_aligned.float().flatten(), logits_ser.float().flatten(), dim=0).item()
        assert kv_k_cos > 0.997 and kv_v_cos > 0.997, f"accepted_k={accepted_k}: KV cache diverged ({kv_k_cos}, {kv_v_cos})"
        assert idx_cos > 0.997, f"accepted_k={accepted_k}: DSA index cache diverged (cos={idx_cos})"
        assert torch.equal(tok_aligned, tok_ser), f"accepted_k={accepted_k}: next token diverged"
        assert cos_h > 0.998, f"accepted_k={accepted_k}: hidden cos {cos_h}"
        assert cos_l > 0.998, f"accepted_k={accepted_k}: logits cos {cos_l}"
    print("[Cache absorption consistency] Passed for all accepted_k in (1, 2, 3, 4) with identical next draft tokens and cos > 0.998!")


# ---------------------------------------------------------------------------
# 4. TP2 end-to-end sharded MTP rollout parity against TP1
# ---------------------------------------------------------------------------


@torch.no_grad()
def test_mtp_tp2_sharded_parity_real_weights(mtp_bundle) -> None:
    manifest = mtp_bundle["manifest"]
    cfg: Mistral5Config = mtp_bundle["config"]
    device: torch.device = mtp_bundle["device"]
    tok_embeddings: torch.Tensor = mtp_bundle["tok_embeddings"]
    mtp_tp1: PreparedMistral5MTP = mtp_bundle["mtp"]
    pool_tp1: MTPPool = mtp_bundle["pool"]

    # Prepare TP1 reference rollout output.
    prefix_len = 8
    prompt_tokens = torch.tensor([1, 200, 400, 800, 1600, 3200, 6400, 12800, 25600], dtype=torch.int64, device=device)
    prompt_hiddens = _synthetic_target_hidden(tok_embeddings, prompt_tokens, seed=202606)
    page_table = torch.tensor([[0, 1]], dtype=torch.int32, device=device)

    pool_tp1.zero_()
    mtp_tp1.absorb(prompt_tokens[1:prefix_len], prompt_hiddens[: prefix_len - 1], page_table=page_table[0])
    out_tp1 = mtp_tp1.rollout(
        prompt_tokens[prefix_len : prefix_len + 1],
        prompt_hiddens[prefix_len - 1 : prefix_len],
        positions=torch.tensor([prefix_len - 1], dtype=torch.int64, device=device),
        page_table=page_table,
        depth=3,
    )
    tp1_tokens = out_tp1.draft_tokens.clone()
    tp1_hidden = out_tp1.hidden_states.clone()

    # Load TP2 rank 0 and rank 1 weights on GPU 2 and wire an in-process 2-rank all_reduce / vocab_all_gather.
    rank_weights = []
    rank_lm_heads = []
    for rank in (0, 1):
        with Mistral5WeightLoader(
            manifest,
            device,
            shard=TensorParallelShard(rank, 2),
            prefixes=("output.", "mtp_"),
            include_mtp=True,
        ) as loader:
            rank_lm_heads.append(loader.load_lm_head(temporary=True))
            rank_weights.append(loader.load_mtp(0, prepare_b12x=True, temporary=True))

    barrier = threading.Barrier(2)
    reduce_slots: list[torch.Tensor | None] = [None, None]
    gather_slots: list[torch.Tensor | None] = [None, None]

    def make_all_reduce(rank: int):
        def _ar(tensor: torch.Tensor, *, out: torch.Tensor | None = None) -> torch.Tensor:
            reduce_slots[rank] = tensor
            barrier.wait()
            # Synchronize streams across threads on the same GPU before summing.
            torch.cuda.synchronize(device)
            barrier.wait()
            total = (reduce_slots[0].float() + reduce_slots[1].float()).to(tensor.dtype)
            barrier.wait()
            dst = tensor if out is None else out
            dst.copy_(total)
            torch.cuda.synchronize(device)
            barrier.wait()
            return dst

        return _ar

    def make_vocab_gather(rank: int):
        def _ag(local_logits: torch.Tensor, full_out: torch.Tensor) -> torch.Tensor:
            gather_slots[rank] = local_logits
            barrier.wait()
            torch.cuda.synchronize(device)
            barrier.wait()
            half = local_logits.shape[1]
            full_out[:, :half].copy_(gather_slots[0])
            full_out[:, half:].copy_(gather_slots[1])
            torch.cuda.synchronize(device)
            barrier.wait()
            return full_out

        return _ag

    pools_tp2 = [MTPPool.allocate(4, device=device, head_dim=cfg.head_dim) for _ in (0, 1)]
    mtps_tp2 = [
        PreparedMistral5MTP(
            cfg,
            rank_weights[r],
            tok_embeddings,
            rank_lm_heads[r],
            pools_tp2[r],
            max_batch_size=1,
            max_prefill_tokens=64,
            max_pages_per_seq=4,
            shard=TensorParallelShard(r, 2),
            all_reduce=make_all_reduce(r),
            vocab_all_gather=make_vocab_gather(r),
            name=f"mistral5.mtp.tp2.r{r}",
        )
        for r in (0, 1)
    ]
    for r in (0, 1):
        assert mtps_tp2[r]._decode._use_disjoint_reduce is True
        assert mtps_tp2[r]._prefill._use_disjoint_reduce is True

    try:
        def _run_rank(r: int):
            mtps_tp2[r].absorb(
                prompt_tokens[1:prefix_len], prompt_hiddens[: prefix_len - 1], page_table=page_table[0]
            )
            res = mtps_tp2[r].rollout(
                prompt_tokens[prefix_len : prefix_len + 1],
                prompt_hiddens[prefix_len - 1 : prefix_len],
                positions=torch.tensor([prefix_len - 1], dtype=torch.int64, device=device),
                page_table=page_table,
                depth=3,
            )
            return res.draft_tokens.clone(), res.hidden_states.clone()

        with ThreadPoolExecutor(max_workers=2) as pool_exec:
            f0 = pool_exec.submit(_run_rank, 0)
            f1 = pool_exec.submit(_run_rank, 1)
            r0_tok, r0_hid = f0.result()
            r1_tok, r1_hid = f1.result()

        assert torch.equal(r0_tok, r1_tok), "TP2 ranks disagreed on drafted tokens"
        cos_tp2 = F.cosine_similarity(r0_hid.float().flatten(), tp1_hidden.float().flatten(), dim=0).item()
        max_diff_tp2 = (r0_hid.float() - tp1_hidden.float()).abs().max().item()
        print(
            f"\n[TP2 vs TP1 depth-3 rollout] "
            f"tp2_tokens={r0_tok[0].tolist()}, tp1_tokens={tp1_tokens[0].tolist()}, "
            f"cos={cos_tp2:.6f}, max_abs={max_diff_tp2:.5f}"
        )
        assert cos_tp2 > 0.999
        assert torch.equal(r0_tok, tp1_tokens)
    finally:
        for m in mtps_tp2:
            m.close()


# ---------------------------------------------------------------------------
# 5. End-to-end 32-layer GDP verify + speculative_state commit & conv rollback
# ---------------------------------------------------------------------------


def _serial_conv_step_reference(
    raw_x: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-token causal depthwise conv1d + SiLU matching b12x short_conv (round_before_silu=True).

    ``conv_state`` is ``[3, C]`` BF16 (oldest to newest); returns ``(out [C], new_state [3, C])``.
    """
    acc = (
        conv_state[0].float() * conv_weight[:, 0].float()
        + conv_state[1].float() * conv_weight[:, 1].float()
        + conv_state[2].float() * conv_weight[:, 2].float()
        + raw_x.float() * conv_weight[:, 3].float()
    )
    conv = acc.to(torch.bfloat16).float()
    out = (conv * torch.sigmoid(conv)).to(torch.bfloat16)
    new_state = torch.stack((conv_state[1], conv_state[2], raw_x), dim=0)
    return out, new_state


def _prepare_serial_gdp_plan(
    cfg: Mistral5Config,
    max_seqs: int,
    max_slots: int,
    device: torch.device,
    *,
    null_state_index: int | None,
):
    caps = gdp_decode.Caps(
        device=device,
        max_tokens=max_seqs,
        max_seqs=max_seqs,
        max_state_slots=max_slots,
        heads=cfg.gdp.n_v_heads,
        num_householder=cfg.gdp.num_householder,
        key_head_dim=cfg.gdp.qk_head_dim,
        value_head_dim=cfg.gdp.v_head_dim,
        max_width=1,
        model_dtype=torch.bfloat16,
        state_dtype=torch.float32,
        qk_l2norm=True,
        fused_gate=True,
        null_state_index=null_state_index,
        recover_speculative_state=False,
    )
    a_t = torch.zeros((max_seqs, cfg.gdp.n_v_heads), dtype=torch.bfloat16, device=device)
    b_t = torch.zeros((max_seqs, cfg.gdp.n_v_heads, cfg.gdp.num_householder), dtype=torch.bfloat16, device=device)
    a_log = torch.zeros((cfg.gdp.n_v_heads,), dtype=torch.float32, device=device)
    dt_bias = torch.zeros((cfg.gdp.n_v_heads,), dtype=torch.float32, device=device)
    slots = torch.zeros((max_seqs,), dtype=torch.int32, device=device)
    inv = gdp_decode.invocation_from_tensors(a=a_t, b=b_t, state_indices=slots, A_log=a_log, dt_bias=dt_bias)
    plan = gdp_decode.plan(caps, invocation=inv)

    q = torch.zeros((max_seqs, cfg.gdp.n_v_heads, cfg.gdp.qk_head_dim), dtype=torch.bfloat16, device=device)
    k = torch.zeros((max_seqs, cfg.gdp.n_v_heads, cfg.gdp.num_householder, cfg.gdp.qk_head_dim), dtype=torch.bfloat16, device=device)
    v = torch.zeros((max_seqs, cfg.gdp.n_v_heads, cfg.gdp.num_householder, cfg.gdp.v_head_dim), dtype=torch.bfloat16, device=device)
    state = torch.zeros((max_slots, cfg.gdp.n_v_heads, cfg.gdp.v_head_dim, cfg.gdp.qk_head_dim), dtype=torch.float32, device=device)
    qsl = torch.zeros((max_seqs + 1,), dtype=torch.int32, device=device)
    nseqs = torch.zeros((1,), dtype=torch.int32, device=device)
    ntoks = torch.zeros((1,), dtype=torch.int32, device=device)
    out = torch.zeros((max_seqs, cfg.gdp.n_v_heads, cfg.gdp.v_head_dim), dtype=torch.bfloat16, device=device)

    def _prime(st):
        (spec,) = st.layout.scratch_specs()
        sc = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
        bd = st.bind(
            _plan=plan,
            scratch=sc,
            q=q,
            k=k,
            v=v,
            a=a_t,
            b=b_t,
            A_log=a_log,
            dt_bias=dt_bias,
            recurrent_state=state,
            query_start_loc=qsl,
            state_indices=slots,
            num_seqs=nseqs,
            num_tokens=ntoks,
            output=out,
        )
        return PreparedCall(run=lambda: st.run(bd, decay_lower_bound=cfg.gdp.decay_lower_bound), owners=(sc, bd))

    session = PreparationSession(device=device, autotune=False, compile_workers=0)
    session.prepare((plan.request(name="serial_gdp_ref", prepare_call=_prime),))
    (spec,) = plan.scratch_specs()
    scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
    return session, plan, scratch


@pytest.mark.parametrize("width", (4, 8))
@pytest.mark.parametrize("conv_mode", ("pos_channel_3", "short_conv_tail"))
@torch.no_grad()
def test_speculative_state_32layer_gdp_and_conv_rollback_all_accepted_lens(conv_mode: str, width: int) -> None:
    snap = _snapshot_path()
    device = _require_cuda()
    cfg = Mistral5Config.load(snap)

    num_layers = 32
    max_seqs = width + 2  # width + 1 active sequences covering accepted_len in 0..width + 1 null slot (0)
    max_slots = width + 4  # slot 0 = null, slots 1..width+1 = active, slot width+2 = untouched sentinel
    heads = cfg.gdp.n_v_heads
    H = cfg.gdp.num_householder
    kd = cfg.gdp.qk_head_dim
    vd = cfg.gdp.v_head_dim
    conv_dim = cfg.gdp.conv_dim

    gen = torch.Generator(device=device)
    gen.manual_seed(202607 if conv_mode == "pos_channel_3" else 202608)

    # Initial recurrent states [32, max_slots, 24, 64, 128] FP32 and conv states across all 32 GDP layers.
    recurrent_spec = [
        torch.randn((max_slots, heads, vd, kd), generator=gen, device=device, dtype=torch.float32) * 0.1
        for _ in range(num_layers)
    ]
    recurrent_serial = [s.clone() for s in recurrent_spec]

    if conv_mode == "pos_channel_3":
        conv_spec = [
            (torch.randn((max_slots, GDP_CONV_STATE_LEN, conv_dim), generator=gen, device=device) * 0.2).to(torch.bfloat16)
            for _ in range(num_layers)
        ]
        # Keep reference conv_serial always in [max_slots, 3, conv_dim].
        conv_serial = [c.clone() for c in conv_spec]
    else:
        # b12x.sequence.short_conv layout: [max_slots, conv_dim, 3 + max_spec(3)] = [max_slots, conv_dim, 6].
        conv_spec = [
            torch.zeros((max_slots, conv_dim, GDP_CONV_STATE_LEN + width - 1), dtype=torch.bfloat16, device=device)
            for _ in range(num_layers)
        ]
        conv_serial = []
        for l in range(num_layers):
            init_hist = (torch.randn((max_slots, GDP_CONV_STATE_LEN, conv_dim), generator=gen, device=device) * 0.2).to(
                torch.bfloat16
            )
            conv_spec[l][:, :, :GDP_CONV_STATE_LEN].copy_(init_hist.transpose(1, 2))
            conv_serial.append(init_hist.clone())

    # Active requests: slots [1..width+1, 0] with accepted_lens [0..width, 2].
    slots = torch.tensor([*range(1, width + 2), 0], dtype=torch.int32, device=device)
    accepted_lens = torch.tensor([*range(width + 1), 2], dtype=torch.int32, device=device)
    query_start_loc = torch.arange(0, (max_seqs + 1) * width, width, dtype=torch.int32, device=device)
    num_seqs = torch.tensor([max_seqs], dtype=torch.int32, device=device)
    num_tokens = torch.tensor([max_seqs * width], dtype=torch.int32, device=device)

    spec_state = Mistral5SpeculativeState(
        cfg,
        max_seqs=max_seqs,
        max_state_slots=max_slots,
        device=device,
        max_width=width,
        null_state_index=0,
        allocate_conv_verify_inputs=(conv_mode == "pos_channel_3"),
    )
    serial_session, serial_plan, serial_scratch = _prepare_serial_gdp_plan(
        cfg, max_seqs, max_slots, device, null_state_index=0
    )

    sc_session = None
    try:
        spec_state.bind_recurrent_states(recurrent_spec)
        spec_state.bind_conv_states(conv_spec)

        # Optional b12x short_conv plan when testing the 6-column speculative-tail mode.
        sc_plan = None
        sc_scratch = None
        if conv_mode == "short_conv_tail":
            sc_caps = short_conv.Caps(
                device=device,
                mode="decode",
                channels=conv_dim,
                kernel_size=GDP_CONV_KERNEL_SIZE,
                max_tokens=max_seqs * width,
                max_seqs=max_seqs,
                max_state_slots=max_slots,
                max_speculative_tokens=width - 1,
                round_before_silu=True,
            )
            dummy_x = torch.zeros((max_seqs * width, conv_dim), dtype=torch.bfloat16, device=device)
            dummy_w = torch.zeros((conv_dim, GDP_CONV_KERNEL_SIZE), dtype=torch.bfloat16, device=device)
            dummy_out = torch.zeros_like(dummy_x)
            dummy_slots64 = torch.where(slots == 0, -1, slots).to(torch.int64)
            dummy_fresh = torch.zeros((max_seqs,), dtype=torch.bool, device=device)
            dummy_prev_acc = torch.ones((max_seqs,), dtype=torch.int32, device=device)
            sc_inv = short_conv.invocation_from_tensors(
                x=dummy_x,
                conv_weight=dummy_w,
                query_start_loc=query_start_loc,
                state_slot_ids=dummy_slots64,
                state_is_fresh=dummy_fresh,
                num_accepted_tokens=dummy_prev_acc,
                num_seqs=num_seqs,
                num_tokens=num_tokens,
                conv_state=conv_spec[0],
                out=dummy_out,
            )
            sc_plan = short_conv.plan(sc_caps, invocation=sc_inv)
            sc_session = PreparationSession(device=device, autotune=False, compile_workers=0)

            def _prime_sc(st):
                (sp,) = sc_plan.scratch_specs()
                sc_buf = torch.empty(sp.shape, dtype=sp.dtype, device=sp.device)
                orig = conv_spec[0].clone()
                bd = st.bind(
                    plan=sc_plan,
                    scratch=sc_buf,
                    x=dummy_x,
                    conv_weight=dummy_w,
                    query_start_loc=query_start_loc,
                    state_slot_ids=dummy_slots64,
                    state_is_fresh=dummy_fresh,
                    num_accepted_tokens=dummy_prev_acc,
                    num_seqs=num_seqs,
                    num_tokens=num_tokens,
                    conv_state=conv_spec[0],
                    out=dummy_out,
                )
                return PreparedCall(
                    run=lambda: st.run(bd),
                    restore=lambda: conv_spec[0].copy_(orig),
                    owners=(sc_buf, bd),
                )

            sc_session.prepare((sc_plan.request(name="short_conv_verify", prepare_call=_prime_sc),))
            (sp,) = sc_plan.scratch_specs()
            sc_scratch = torch.empty(sp.shape, dtype=sp.dtype, device=device)

        # Snapshot pre-verify conv history across all 32 layers (1 launch).
        spec_state.prepare_verify_round(source_state_indices=slots, num_seqs=num_seqs)

        # Run all 32 GDP layers' conv verify + GDP recurrent verify (width=4).
        conv_out_buf = torch.empty((max_seqs * width, conv_dim), dtype=torch.bfloat16, device=device)
        gdp_out_buf = torch.empty((max_seqs * width, heads, vd), dtype=torch.bfloat16, device=device)
        q_dim = cfg.gdp.q_dim
        k_dim = cfg.gdp.k_dim
        slots64 = torch.where(slots == 0, -1, slots).to(torch.int64)
        fresh_false = torch.zeros((max_seqs,), dtype=torch.bool, device=device)
        prev_acc_one = torch.ones((max_seqs,), dtype=torch.int32, device=device)

        per_layer_inputs = []
        for layer in range(num_layers):
            raw_x = (torch.randn((max_seqs * width, conv_dim), generator=gen, device=device) * 0.25).to(torch.bfloat16)
            conv_w = (torch.randn((conv_dim, GDP_CONV_KERNEL_SIZE), generator=gen, device=device) * 0.25).to(torch.bfloat16)
            a_in = (torch.randn((max_seqs * width, heads), generator=gen, device=device) * 0.25).to(torch.bfloat16)
            b_in = (torch.randn((max_seqs * width, heads, H), generator=gen, device=device) * 0.25).to(torch.bfloat16)
            a_log = torch.randn((heads,), generator=gen, device=device, dtype=torch.float32) * 0.2 - 1.0
            dt_bias = torch.randn((heads,), generator=gen, device=device, dtype=torch.float32) * 0.2

            if conv_mode == "pos_channel_3":
                spec_state.conv_state.verify_layer_conv(
                    layer,
                    raw_x,
                    conv_w,
                    query_start_loc,
                    slots,
                    num_seqs,
                    conv_out_buf,
                )
            else:
                assert sc_plan is not None and sc_scratch is not None
                sc_b = short_conv.bind(
                    sc_plan,
                    scratch=sc_scratch,
                    x=raw_x,
                    conv_weight=conv_w,
                    query_start_loc=query_start_loc,
                    state_slot_ids=slots64,
                    state_is_fresh=fresh_false,
                    num_accepted_tokens=prev_acc_one,
                    num_seqs=num_seqs,
                    num_tokens=num_tokens,
                    conv_state=conv_spec[layer],
                    out=conv_out_buf,
                )
                short_conv.run(sc_b)

            q_in = conv_out_buf[:, :q_dim].reshape(max_seqs * width, heads, kd).contiguous()
            k_in = conv_out_buf[:, q_dim : q_dim + k_dim].reshape(max_seqs * width, heads, H, kd).contiguous()
            v_in = conv_out_buf[:, q_dim + k_dim :].reshape(max_seqs * width, heads, H, vd).contiguous()

            before_state = recurrent_spec[layer].clone()
            gdp_b = spec_state.bind_gdp_layer_verify(
                layer,
                q=q_in,
                k=k_in,
                v=v_in,
                a=a_in,
                b=b_in,
                A_log=a_log,
                dt_bias=dt_bias,
                query_start_loc=query_start_loc,
                state_indices=slots,
                num_seqs=num_seqs,
                num_tokens=num_tokens,
                output=gdp_out_buf,
            )
            spec_state.run_gdp_layer_verify(gdp_b)
            # Verification with recover_speculative_state=True must leave recurrent_state bitwise unchanged.
            assert torch.equal(recurrent_spec[layer], before_state), f"Layer {layer} verify mutated recurrent_state"
            per_layer_inputs.append((raw_x, conv_w, a_in, b_in, a_log, dt_bias, conv_out_buf.clone(), gdp_out_buf.clone()))

        # Commit all 32 layers' GDP recurrent states + conv histories + last_hidden in one commit_round call!
        target_hidden = (torch.randn((max_seqs * width, cfg.dim), generator=gen, device=device) * 0.5).to(torch.bfloat16)
        init_last_hidden = spec_state.last_hidden.clone()
        spec_state.commit_round(
            source_state_indices=slots,
            accepted_lens=accepted_lens,
            num_seqs=num_seqs,
            use_conv_tail=(conv_mode == "short_conv_tail"),
            target_hidden=target_hidden,
            query_start_loc=query_start_loc,
        )
        torch.cuda.synchronize(device)

        # Verify last_hidden updates for accepted_lens [0..width, 2] on slots [1..width+1, 0].
        assert torch.equal(spec_state.last_hidden[1], init_last_hidden[1])  # accepted_len == 0 untouched
        assert torch.equal(spec_state.last_hidden[0], init_last_hidden[0])  # null slot 0 untouched
        assert torch.equal(spec_state.last_hidden[width + 2], init_last_hidden[width + 2])  # unscheduled sentinel untouched
        for r in range(1, width + 1):
            slot = int(slots[r].item())
            acc = int(accepted_lens[r].item())
            expected_h = target_hidden[r * width + acc - 1]
            assert torch.equal(spec_state.last_hidden[slot], expected_h)

        # Run serial reference for each layer across accepted_len steps for every sequence.
        one_qsl = torch.arange(0, max_seqs + 1, dtype=torch.int32, device=device)
        one_ntoks = torch.tensor([max_seqs], dtype=torch.int32, device=device)
        serial_out = torch.empty((max_seqs, heads, vd), dtype=torch.bfloat16, device=device)

        for layer in range(num_layers):
            raw_x, conv_w, a_in, b_in, a_log, dt_bias, verify_conv_out, verify_gdp_out = per_layer_inputs[layer]
            # Step token t = 0..3 serially only for sequences where t < accepted_len (and slot != 0).
            for t in range(width):
                step_slots = []
                step_q = torch.zeros((max_seqs, heads, kd), dtype=torch.bfloat16, device=device)
                step_k = torch.zeros((max_seqs, heads, H, kd), dtype=torch.bfloat16, device=device)
                step_v = torch.zeros((max_seqs, heads, H, vd), dtype=torch.bfloat16, device=device)
                step_a = torch.zeros((max_seqs, heads), dtype=torch.bfloat16, device=device)
                step_b = torch.zeros((max_seqs, heads, H), dtype=torch.bfloat16, device=device)
                for r in range(max_seqs):
                    slot = int(slots[r].item())
                    acc = int(accepted_lens[r].item())
                    if slot != 0 and t < acc:
                        tok_idx = r * width + t
                        c_out, new_cs = _serial_conv_step_reference(raw_x[tok_idx], conv_w, conv_serial[layer][slot])
                        conv_serial[layer][slot].copy_(new_cs)
                        assert torch.equal(c_out, verify_conv_out[tok_idx]), (
                            f"Layer {layer} seq {r} step {t} conv verify output mismatch"
                        )
                        step_q[r].copy_(c_out[:q_dim].view(heads, kd))
                        step_k[r].copy_(c_out[q_dim : q_dim + k_dim].view(heads, H, kd))
                        step_v[r].copy_(c_out[q_dim + k_dim :].view(heads, H, vd))
                        step_a[r].copy_(a_in[tok_idx])
                        step_b[r].copy_(b_in[tok_idx])
                        step_slots.append(slot)
                    else:
                        step_slots.append(0)  # Null slot skips state update cleanly.
                step_slot_t = torch.tensor(step_slots, dtype=torch.int32, device=device)
                sb = gdp_decode.bind(
                    serial_plan,
                    scratch=serial_scratch,
                    q=step_q,
                    k=step_k,
                    v=step_v,
                    a=step_a,
                    b=step_b,
                    A_log=a_log,
                    dt_bias=dt_bias,
                    recurrent_state=recurrent_serial[layer],
                    query_start_loc=one_qsl,
                    state_indices=step_slot_t,
                    num_seqs=num_seqs,
                    num_tokens=one_ntoks,
                    output=serial_out,
                )
                gdp_decode.run(sb, decay_lower_bound=cfg.gdp.decay_lower_bound)
                for r in range(max_seqs):
                    slot = int(slots[r].item())
                    acc = int(accepted_lens[r].item())
                    if slot != 0 and t < acc:
                        assert torch.equal(serial_out[r], verify_gdp_out[r * width + t]), (
                            f"Layer {layer} seq {r} step {t} GDP output mismatch"
                        )

            # Bitwise equality across ALL slots (0=null, 1..5=accepted 0..4, 6..7=untouched) and ALL 32 layers!
            assert torch.equal(recurrent_spec[layer], recurrent_serial[layer]), (
                f"[{conv_mode}] Layer {layer} committed GDP recurrent_state mismatch"
            )
            if conv_mode == "pos_channel_3":
                actual_conv = conv_spec[layer]
            else:
                actual_conv = conv_spec[layer][:, :, :GDP_CONV_STATE_LEN].transpose(1, 2)
            assert torch.equal(actual_conv, conv_serial[layer]), (
                f"[{conv_mode}] Layer {layer} committed conv_state mismatch"
            )
        print(
            f"\n[32-layer GDP + conv ({conv_mode}) rollback] "
            f"0-ULP bitwise match across all 32 layers (width={width}) and accepted_len in 0..{width} + null/untouched slots! "
            f"spec_state={spec_state.nbytes / (1024**2):.2f} MiB"
        )
    finally:
        spec_state.close()
        serial_session.close()
        if sc_session is not None:
            sc_session.close()


# ---------------------------------------------------------------------------
# 6. CUDA graph capture + replay (zero allocations + SM120 latency benchmark)
# ---------------------------------------------------------------------------


@torch.no_grad()
def test_cuda_graph_zero_alloc_mtp_rollout_and_32layer_speculative_commit(mtp_bundle) -> None:
    cfg: Mistral5Config = mtp_bundle["config"]
    device: torch.device = mtp_bundle["device"]
    tok_embeddings: torch.Tensor = mtp_bundle["tok_embeddings"]
    mtp: PreparedMistral5MTP = mtp_bundle["mtp"]
    pool: MTPPool = mtp_bundle["pool"]

    # --- Part A: MTP depth-3 rollout CUDA graph capture, replay, zero-alloc, and latency ---
    batch = 1
    prefix_len = 16
    prompt_tokens = torch.arange(100, 100 + prefix_len + 2, dtype=torch.int64, device=device)
    prompt_hiddens = _synthetic_target_hidden(tok_embeddings, prompt_tokens, seed=202609)
    page_table = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device=device)

    pool.zero_()
    mtp.absorb(prompt_tokens[1:prefix_len], prompt_hiddens[: prefix_len - 1], page_table=page_table[0])

    # Fixed caller-owned graph inputs/outputs.
    g_tok = prompt_tokens[prefix_len : prefix_len + 1].clone()
    g_hid = prompt_hiddens[prefix_len - 1 : prefix_len].clone()
    g_pos = torch.tensor([prefix_len - 1], dtype=torch.int64, device=device)
    g_draft = torch.zeros((batch, 3), dtype=torch.int64, device=device)
    g_out_hid = torch.zeros((batch, 3, cfg.dim), dtype=torch.bfloat16, device=device)

    # Warmup outside capture.
    mtp.rollout(g_tok, g_hid, positions=g_pos, page_table=page_table, depth=3, out_draft_tokens=g_draft, out_hidden=g_out_hid)
    torch.cuda.synchronize(device)
    eager_draft = g_draft.clone()
    eager_hid = g_out_hid.clone()

    # Capture CUDA graph.
    rollout_graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize(device)
    mem_before_capture = torch.cuda.memory_allocated(device)
    with torch.cuda.graph(rollout_graph):
        mtp.rollout(
            g_tok, g_hid, positions=g_pos, page_table=page_table, depth=3, out_draft_tokens=g_draft, out_hidden=g_out_hid
        )
    torch.cuda.synchronize(device)
    mem_after_capture = torch.cuda.memory_allocated(device)

    # Replay with mutated inputs (different token/hidden) and assert zero allocations + exact match to eager.
    g_draft.zero_()
    g_out_hid.zero_()
    mem_before_replay = torch.cuda.memory_allocated(device)
    rollout_graph.replay()
    torch.cuda.synchronize(device)
    mem_after_replay = torch.cuda.memory_allocated(device)
    assert mem_after_capture == mem_before_capture, (
        f"MTP rollout CUDA graph capture allocated {mem_after_capture - mem_before_capture} bytes"
    )
    assert mem_after_replay == mem_before_replay, (
        f"MTP rollout CUDA graph replay allocated {mem_after_replay - mem_before_replay} bytes"
    )
    assert torch.equal(g_draft, eager_draft)
    # b12x W4A8 MoE accumulates top-10 experts via BF16 atomicAdd; verify graph replay matches eager within hardware atomicAdd noise.
    cos_g0 = F.cosine_similarity(g_out_hid[0, 0].float(), eager_hid[0, 0].float(), dim=0).item()
    cos_g_all = F.cosine_similarity(g_out_hid.float().flatten(), eager_hid.float().flatten(), dim=0).item()
    assert cos_g0 > 0.9998, f"Graph replay step-0 hidden cosine too low: {cos_g0}"
    assert cos_g_all > 0.998, f"Graph replay depth-3 hidden cosine too low: {cos_g_all}"

    # Mutate input token & hidden and confirm graph replay matches fresh eager rollout.
    g_tok.copy_(prompt_tokens[prefix_len + 1 : prefix_len + 2])
    g_hid.copy_(prompt_hiddens[prefix_len : prefix_len + 1])
    rollout_graph.replay()
    torch.cuda.synchronize(device)
    replay_draft_2 = g_draft.clone()
    replay_hid_2 = g_out_hid.clone()

    eager_2 = mtp.rollout(g_tok, g_hid, positions=g_pos, page_table=page_table, depth=3)
    torch.cuda.synchronize(device)
    assert torch.equal(replay_draft_2, eager_2.draft_tokens)
    assert F.cosine_similarity(replay_hid_2[0, 0].float(), eager_2.hidden_states[0, 0].float(), dim=0).item() > 0.9998
    assert F.cosine_similarity(replay_hid_2.float().flatten(), eager_2.hidden_states.float().flatten(), dim=0).item() > 0.998

    # Benchmark SM120 depth-3 rollout latency (CUDA graph replay, 50 iterations after 10 warmup).
    for _ in range(10):
        rollout_graph.replay()
    torch.cuda.synchronize(device)
    iters = 50
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        rollout_graph.replay()
        ends[i].record()
    torch.cuda.synchronize(device)
    lat_ms = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    median_ms = lat_ms[iters // 2]
    mean_ms = sum(lat_ms) / iters

    # --- Part B: 32-layer GDP + conv rollback CUDA graph capture + zero-alloc replay ---
    num_layers = 32
    max_seqs = 4
    max_slots = 6
    heads = cfg.gdp.n_v_heads
    H = cfg.gdp.num_householder
    kd = cfg.gdp.qk_head_dim
    vd = cfg.gdp.v_head_dim
    conv_dim = cfg.gdp.conv_dim
    width = MAX_VERIFY_WIDTH

    spec_state = Mistral5SpeculativeState(
        cfg,
        max_seqs=max_seqs,
        max_state_slots=max_slots,
        device=device,
        max_width=width,
        null_state_index=0,
    )
    try:
        rec_states = [
            torch.randn((max_slots, heads, vd, kd), dtype=torch.float32, device=device) * 0.1
            for _ in range(num_layers)
        ]
        conv_states = [
            (torch.randn((max_slots, GDP_CONV_STATE_LEN, conv_dim), device=device) * 0.2).to(torch.bfloat16)
            for _ in range(num_layers)
        ]
        spec_state.bind_recurrent_states(rec_states)
        spec_state.bind_conv_states(conv_states)

        slots = torch.tensor([1, 2, 3, 4], dtype=torch.int32, device=device)
        nseqs = torch.tensor([max_seqs], dtype=torch.int32, device=device)
        qsl = torch.arange(0, (max_seqs + 1) * width, width, dtype=torch.int32, device=device)
        target_hid = torch.randn((max_seqs * width, cfg.dim), dtype=torch.bfloat16, device=device)

        spec_state.source_state_indices.copy_(slots)
        spec_state.final_state_indices.copy_(slots)
        spec_state.num_seqs.copy_(nseqs)
        spec_state.accepted_lens.copy_(torch.tensor([0, 1, 2, 4], dtype=torch.int32, device=device))

        # Populate non-zero recovery caches and verify_inputs.
        spec_state.gdp_records.delta_cache.normal_(0.0, 0.05)
        spec_state.gdp_records.k_cache.normal_(0.0, 0.05)
        spec_state.gdp_records.decay_cache.fill_(0.95)
        assert spec_state.conv_state.verify_inputs is not None
        spec_state.conv_state.verify_inputs.normal_(0.0, 0.1)

        # Warmup prepare + commit.
        spec_state.prepare_verify_round()
        spec_state.commit_round(target_hidden=target_hid, query_start_loc=qsl)
        torch.cuda.synchronize(device)

        # Save clean baseline states before capture & replay check.
        base_rec = [s.clone() for s in rec_states]
        base_conv = [c.clone() for c in conv_states]

        commit_graph = torch.cuda.CUDAGraph()
        mem_c0 = torch.cuda.memory_allocated(device)
        with torch.cuda.graph(commit_graph):
            spec_state.prepare_verify_round()
            spec_state.commit_round(target_hidden=target_hid, query_start_loc=qsl)
        torch.cuda.synchronize(device)
        mem_c1 = torch.cuda.memory_allocated(device)
        assert mem_c1 == mem_c0, f"32-layer commit graph capture allocated {mem_c1 - mem_c0} bytes"

        # Replay across mutated accepted_lens = (0, 1, 2, 3) and (4, 3, 2, 0) and compare against eager.
        for acc_vec in ([0, 1, 2, 3], [4, 3, 2, 0]):
            for l in range(num_layers):
                rec_states[l].copy_(base_rec[l])
                conv_states[l].copy_(base_conv[l])
            spec_state.accepted_lens.copy_(torch.tensor(acc_vec, dtype=torch.int32, device=device))
            mem_r0 = torch.cuda.memory_allocated(device)
            commit_graph.replay()
            torch.cuda.synchronize(device)
            mem_r1 = torch.cuda.memory_allocated(device)
            assert mem_r1 == mem_r0, f"32-layer commit graph replay allocated {mem_r1 - mem_r0} bytes"
            graph_rec = [s.clone() for s in rec_states]
            graph_conv = [c.clone() for c in conv_states]

            for l in range(num_layers):
                rec_states[l].copy_(base_rec[l])
                conv_states[l].copy_(base_conv[l])
            spec_state.prepare_verify_round()
            spec_state.commit_round(target_hidden=target_hid, query_start_loc=qsl)
            torch.cuda.synchronize(device)
            for l in range(num_layers):
                assert torch.equal(graph_rec[l], rec_states[l])
                assert torch.equal(graph_conv[l], conv_states[l])

        # Benchmark 32-layer commit latency.
        for _ in range(10):
            commit_graph.replay()
        torch.cuda.synchronize(device)
        c_starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        c_ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        for i in range(iters):
            c_starts[i].record()
            commit_graph.replay()
            c_ends[i].record()
        torch.cuda.synchronize(device)
        c_lat_ms = sorted(s.elapsed_time(e) for s, e in zip(c_starts, c_ends))
        c_median_ms = c_lat_ms[iters // 2]

        peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
        print(
            f"\n[SM120 CUDA Graph Benchmark (B=1)] "
            f"MTP depth-3 rollout: median={median_ms:.3f} ms (mean={mean_ms:.3f} ms, {median_ms / 3.0:.3f} ms/step); "
            f"32-layer GDP+conv prepare+commit (B=4): median={c_median_ms:.3f} ms; "
            f"peak_vram={peak_gib:.3f} GiB"
        )
    finally:
        spec_state.close()


def test_mtp_compact_absorb_lane_and_out_of_range_slot_guard(mtp_bundle) -> None:
    """Verify compact max_absorb_tokens lane matches prefill absorption and skips slot >= total_slots."""
    device = mtp_bundle["device"]
    cfg = mtp_bundle["config"]
    mtp_weights = mtp_bundle["mtp_weights"]
    embedding = mtp_bundle["tok_embeddings"]
    lm_head = mtp_bundle["lm_head"]

    pool_compact = MTPPool.allocate(4, device)
    pool_full = MTPPool.allocate(4, device)
    with PreparedMistral5MTP(
        cfg,
        mtp_weights,
        embedding,
        lm_head,
        pool_compact,
        max_batch_size=4,
        max_prefill_tokens=128,
        max_absorb_tokens=16,
        max_pages_per_seq=4,
        name="m5.mtp.compact",
    ) as mtp_compact, PreparedMistral5MTP(
        cfg,
        mtp_weights,
        embedding,
        lm_head,
        pool_full,
        max_batch_size=4,
        max_prefill_tokens=128,
        max_pages_per_seq=4,
        name="m5.mtp.full",
    ) as mtp_full:
        assert mtp_compact._absorb is not None and mtp_compact._absorb.rows == 16
        assert mtp_compact._absorb.mtp_linear.plan.prepared.selection.config.mode == "a16"
        assert mtp_full._prefill.mtp_linear.plan.prepared.selection.config.mode == "quantized"
        assert mtp_compact._prefill.metadata.shared_page_table
        assert mtp_compact._prefill.metadata.indexer_page_table.stride(0) == 0

        torch.manual_seed(91)
        tokens = torch.randint(100, 10000, (2, 4), dtype=torch.int64, device=device)
        hidden = torch.randn((2, 4, cfg.dim), dtype=torch.bfloat16, device=device) * 0.25
        starts = torch.tensor([0, 3], dtype=torch.int64, device=device)
        counts = torch.tensor([4, 2], dtype=torch.int32, device=device)
        page_tables = torch.tensor([[0, 1, -1, -1], [2, 3, -1, -1]], dtype=torch.int32, device=device)

        mtp_compact.absorb_batch(tokens, hidden, start_positions=starts, counts=counts, page_tables=page_tables)
        mtp_full.absorb_batch(tokens, hidden, start_positions=starts, counts=counts, page_tables=page_tables)
        torch.cuda.synchronize(device)

        # Untouched pages stay bitwise identical across compact (M=16 A16) and full (M=128 quantized) lanes.
        assert torch.equal(pool_compact.key_cache[[1, 3]], pool_full.key_cache[[1, 3]])
        assert torch.equal(pool_compact.value_cache[[1, 3]], pool_full.value_cache[[1, 3]])
        assert torch.equal(pool_compact.index_k_cache[[1, 3]], pool_full.index_k_cache[[1, 3]])
        kv_k_cos = F.cosine_similarity(
            pool_compact.key_cache[[0, 2]].float().flatten(), pool_full.key_cache[[0, 2]].float().flatten(), dim=0
        ).item()
        kv_v_cos = F.cosine_similarity(
            pool_compact.value_cache[[0, 2]].float().flatten(), pool_full.value_cache[[0, 2]].float().flatten(), dim=0
        ).item()
        assert kv_k_cos > 0.997 and kv_v_cos > 0.997, f"Compact vs full absorb KV diverged: k={kv_k_cos}, v={kv_v_cos}"
        fp8_bytes = 64 * 128
        c_fp8 = pool_compact.index_k_cache[:, :fp8_bytes].view(torch.float8_e4m3fn).view(4, 64, 128).float()
        f_fp8 = pool_full.index_k_cache[:, :fp8_bytes].view(torch.float8_e4m3fn).view(4, 64, 128).float()
        c_scale = pool_compact.index_k_cache[:, fp8_bytes:].view(torch.float32).view(4, 64, 1)
        f_scale = pool_full.index_k_cache[:, fp8_bytes:].view(torch.float32).view(4, 64, 1)
        idx_cos = F.cosine_similarity((c_fp8 * c_scale).flatten(), (f_fp8 * f_scale).flatten(), dim=0).item()
        assert idx_cos > 0.997, f"Compact vs full absorb index_k_cache diverged: cos={idx_cos}"

        # Out-of-range physical page (page=99 >= num_pages=4) must be skipped safely by kernel bounds guard.
        before_k = pool_compact.key_cache.clone()
        before_v = pool_compact.value_cache.clone()
        before_idx = pool_compact.index_k_cache.clone()
        bad_tables = torch.tensor([[99, -1, -1, -1], [100, -1, -1, -1]], dtype=torch.int32, device=device)
        mtp_compact.absorb_batch(tokens, hidden, start_positions=starts, counts=counts, page_tables=bad_tables)
        torch.cuda.synchronize(device)
        assert torch.equal(pool_compact.key_cache, before_k)
        assert torch.equal(pool_compact.value_cache, before_v)
        assert torch.equal(pool_compact.index_k_cache, before_idx)

@torch.no_grad()
def test_mtp_rightsized_decode_and_absorb_lanes_real_weights(mtp_bundle) -> None:
    """Verify per-capacity decode/absorb lanes, shared absorb buffers, and prefill_cache_only parity."""
    device = mtp_bundle["device"]
    cfg = mtp_bundle["config"]
    mtp_weights = mtp_bundle["mtp_weights"]
    embedding = mtp_bundle["tok_embeddings"]
    lm_head = mtp_bundle["lm_head"]
    mtp_ref: PreparedMistral5MTP = mtp_bundle["mtp"]
    pool_ref: MTPPool = mtp_bundle["pool"]

    pool_rs = MTPPool.allocate(16, device, head_dim=cfg.head_dim)
    with PreparedMistral5MTP(
        cfg,
        mtp_weights,
        embedding,
        lm_head,
        pool_rs,
        max_batch_size=4,
        max_prefill_tokens=128,
        decode_batch_capacities=(1, 2, 4),
        absorb_capacities=(4, 16, 64, 128),
        prefill_cache_only=True,
        max_pages_per_seq=16,
        name="m5.mtp.rightsized",
    ) as mtp_rs:
        assert mtp_rs.decode_capacities == (1, 2, 4)
        assert mtp_rs.absorb_capacities == (4, 16, 64, 128)
        assert mtp_rs.decode_lane(1).rows == 1
        assert mtp_rs.decode_lane(2).rows == 2
        assert mtp_rs.decode_lane(3).rows == 4
        assert mtp_rs.absorb_lane(4).rows == 4
        assert mtp_rs.absorb_lane(8).rows == 16
        assert mtp_rs.absorb_lane(64).rows == 64

        # Smaller absorb lanes share offset-zero backing storage with the prefill cache-write lane.
        base_ptr = mtp_rs._prefill.input_hidden.data_ptr()
        for cap in (4, 16, 64):
            assert mtp_rs.absorb_lane(cap).input_hidden.data_ptr() == base_ptr

        # disposable_tensors excludes persistent request_ids across all decode lanes.
        disposable_ids = {id(t) for t in mtp_rs.disposable_tensors()}
        for cap in (1, 2, 4):
            assert id(mtp_rs.decode_lane(cap).metadata.request_ids) not in disposable_ids

        # prefill(cache_only=False) fails closed when prefill_cache_only=True.
        with pytest.raises(RuntimeError):
            mtp_rs.prefill(
                torch.tensor([1, 2, 3, 4], dtype=torch.int64, device=device),
                _synthetic_target_hidden(embedding, torch.tensor([1, 2, 3, 4], dtype=torch.int64, device=device), seed=1),
                page_table=torch.tensor([0, 1], dtype=torch.int32, device=device),
                cache_only=False,
            )

        # Verify cache-only absorption + B=1 depth-3 rollout parity against the single-lane reference MTP.
        prefix_len = 12
        prompt_tokens = torch.tensor(
            [1, 300, 900, 1200, 4500, 7800, 11000, 15000, 22000, 33000, 44000, 55000, 66000],
            dtype=torch.int64,
            device=device,
        )
        prompt_hiddens = _synthetic_target_hidden(embedding, prompt_tokens, seed=202611)
        page_table = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device=device)

        pool_ref.zero_()
        pool_rs.zero_()
        mtp_ref.absorb(prompt_tokens[1:prefix_len], prompt_hiddens[: prefix_len - 1], page_table=page_table[0])
        mtp_rs.absorb(prompt_tokens[1:prefix_len], prompt_hiddens[: prefix_len - 1], page_table=page_table[0])
        torch.cuda.synchronize(device)

        pre_key_cos = F.cosine_similarity(
            pool_rs.key_cache[:4].float().flatten(), pool_ref.key_cache[:4].float().flatten(), dim=0
        ).item()
        pre_val_cos = F.cosine_similarity(
            pool_rs.value_cache[:4].float().flatten(), pool_ref.value_cache[:4].float().flatten(), dim=0
        ).item()
        assert pre_key_cos > 0.99999 and pre_val_cos > 0.99999, (
            f"Absorbed KV cache diverged before rollout: k={pre_key_cos}, v={pre_val_cos}"
        )

        step0_tok = prompt_tokens[prefix_len : prefix_len + 1]
        step0_hid = prompt_hiddens[prefix_len - 1 : prefix_len]
        start_pos = torch.tensor([prefix_len - 1], dtype=torch.int64, device=device)

        out_ref = mtp_ref.rollout(step0_tok, step0_hid, positions=start_pos, page_table=page_table, depth=3)
        out_rs = mtp_rs.rollout(step0_tok, step0_hid, positions=start_pos, page_table=page_table, depth=3)
        torch.cuda.synchronize(device)

        assert torch.equal(out_rs.draft_tokens, out_ref.draft_tokens)
        key_cos = F.cosine_similarity(
            pool_rs.key_cache[:4].float().flatten(), pool_ref.key_cache[:4].float().flatten(), dim=0
        ).item()
        val_cos = F.cosine_similarity(
            pool_rs.value_cache[:4].float().flatten(), pool_ref.value_cache[:4].float().flatten(), dim=0
        ).item()
        assert key_cos > 0.9998 and val_cos > 0.9998, f"Post-rollout KV cache diverged: k={key_cos}, v={val_cos}"
        step_floors = (0.9999, 0.9985, 0.9965)
        for step, floor in enumerate(step_floors):
            step_cos = F.cosine_similarity(
                out_rs.hidden_states[0, step].float(), out_ref.hidden_states[0, step].float(), dim=0
            ).item()
            assert step_cos > floor, f"Right-sized B=1 rollout step {step} diverged: cos={step_cos} <= {floor}"
        cos = F.cosine_similarity(
            out_rs.hidden_states.float().flatten(), out_ref.hidden_states.float().flatten(), dim=0
        ).item()
        assert cos > 0.995, f"Right-sized B=1 rollout diverged from padded B=4 lane: cos={cos}"

@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
def test_mtp_quantized_draft_head_nvfp4_and_mxfp8_real_weights(mtp_bundle, fmt: str) -> None:
    """Quantized NVFP4/MXFP8 draft heads preserve MTP proposal quality, budget bytes, and graph replay."""
    from hyperflare_recipes.components.vocabulary import WidenedQuantizedProjection
    from hyperflare_recipes.recipes.mistral5.recipe import _draft_head_bytes
    from hyperflare_recipes.recipes.mistral5.weights import _quantize_draft_head
    from ignition.preparation.persistent import allocated_tensor_bytes

    device = mtp_bundle["device"]
    cfg = mtp_bundle["config"]
    mtp_weights = mtp_bundle["mtp_weights"]
    tok_embeddings = mtp_bundle["tok_embeddings"]
    lm_head = mtp_bundle["lm_head"]
    lm_head_ref_copy = lm_head.clone()

    torch.cuda.synchronize(device)
    before_bytes = allocated_tensor_bytes(device)
    draft_head = _quantize_draft_head(lm_head, fmt, norm_weight=mtp_weights.norm)
    torch.cuda.synchronize(device)
    after_bytes = allocated_tensor_bytes(device)
    assert draft_head is not None
    if fmt == "nvfp4":
        logical_bytes = draft_head.values.nbytes + draft_head.scale_mma.nbytes + draft_head.global_scale.nbytes
    else:
        logical_bytes = (
            draft_head.weight.values.nbytes
            + draft_head.weight.scale_rows.nbytes
            + draft_head.weight.scale_mma.nbytes
        )
    assert logical_bytes == _draft_head_bytes(fmt, 1)
    assert _draft_head_bytes(fmt, 1) <= after_bytes - before_bytes <= _draft_head_bytes(fmt, 1) + 4096

    pool_ref = MTPPool.allocate(4, device)
    pool_q = MTPPool.allocate(4, device)
    with PreparedMistral5MTP(
        cfg,
        mtp_weights,
        tok_embeddings,
        lm_head,
        pool_ref,
        max_batch_size=4,
        max_prefill_tokens=128,
        max_absorb_tokens=16,
        max_pages_per_seq=4,
        prefill_compute_logits=False,
        name=f"m5.mtp.bf16.{fmt}",
    ) as mtp_ref, PreparedMistral5MTP(
        cfg,
        mtp_weights,
        tok_embeddings,
        draft_head,
        pool_q,
        max_batch_size=4,
        max_prefill_tokens=128,
        max_absorb_tokens=16,
        max_pages_per_seq=4,
        prefill_compute_logits=False,
        name=f"m5.mtp.{fmt}",
    ) as mtp_q:
        assert isinstance(mtp_q._decode.lm_head_proj, WidenedQuantizedProjection)
        assert mtp_q._decode.logits_rounded is not None
        assert any(t is mtp_q._decode.logits_rounded for t in mtp_q.disposable_tensors())

        prefix_len = 12
        prompt_tokens = torch.tensor(
            [1, 300, 900, 1200, 4500, 7800, 11000, 15000, 22000, 33000, 44000, 55000, 66000],
            dtype=torch.int64,
            device=device,
        )
        prompt_hiddens = _synthetic_target_hidden(tok_embeddings, prompt_tokens, seed=202612)
        page_table = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device=device)

        mtp_ref.absorb(prompt_tokens[1:prefix_len], prompt_hiddens[: prefix_len - 1], page_table=page_table[0])
        mtp_q.absorb(prompt_tokens[1:prefix_len], prompt_hiddens[: prefix_len - 1], page_table=page_table[0])

        step0_tok = prompt_tokens[prefix_len : prefix_len + 1]
        step0_hid = prompt_hiddens[prefix_len - 1 : prefix_len]
        start_pos = torch.tensor([prefix_len - 1], dtype=torch.int64, device=device)
        meta = MTPMetadata.for_decode_batch(start_pos, page_table)

        h_ref, logits_ref, tok_ref = mtp_ref.step(step0_tok, step0_hid, meta)
        h_q, logits_q, tok_q = mtp_q.step(step0_tok, step0_hid, meta)
        torch.cuda.synchronize(device)

        assert logits_ref is not None and logits_q is not None
        assert logits_q.dtype == torch.float32
        assert logits_q.shape == logits_ref.shape
        h_cos = F.cosine_similarity(h_q.float().flatten(), h_ref.float().flatten(), dim=0).item()
        assert h_cos > 0.999, f"{fmt} pre-head hidden cosine {h_cos:.5f} <= 0.999"
        # Compare quantized draft head directly against exact BF16 lm_head on the same hidden state,
        # isolating head quantization accuracy from independent MXFP8 session ULP noise.
        exact_logits_on_hq = torch.matmul(h_q.float(), lm_head.float().T)
        head_cos = F.cosine_similarity(logits_q.flatten(), exact_logits_on_hq.flatten(), dim=0).item()
        min_cos = 0.992 if fmt == "nvfp4" else 0.999
        assert head_cos > min_cos, f"{fmt} draft head logit cosine {head_cos:.5f} <= {min_cos}"
        top10_ref = torch.topk(exact_logits_on_hq[0], k=10).indices.tolist()
        assert int(tok_q[0].item()) in top10_ref, (
            f"{fmt} argmax {int(tok_q[0].item())} not in BF16 top-10 {top10_ref} (BF16 top1={int(tok_ref[0].item())})"
        )

        # Verify zero-alloc CUDA graph capture & replay of depth-3 rollout with quantized draft head.
        eager_tokens = mtp_q.rollout(
            step0_tok, step0_hid, positions=start_pos, page_table=page_table, depth=3
        ).draft_tokens.clone()
        torch.cuda.synchronize(device)
        alloc_before_capture = torch.cuda.memory_allocated(device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out_graph = mtp_q.rollout(step0_tok, step0_hid, positions=start_pos, page_table=page_table, depth=3)
        torch.cuda.synchronize(device)
        assert torch.cuda.memory_allocated(device) == alloc_before_capture

        out_graph.draft_tokens.zero_()
        if mtp_q._decode.logits_rounded is not None:
            mtp_q._decode.logits_rounded.fill_(float("nan"))
        if mtp_q._decode.logits is not None:
            mtp_q._decode.logits.fill_(float("nan"))
        alloc_before_replay = torch.cuda.memory_allocated(device)
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.cuda.memory_allocated(device) == alloc_before_replay
        assert out_graph.draft_tokens.shape == (1, 3)
        if mtp_q._decode.logits is not None:
            assert torch.isfinite(mtp_q._decode.logits[:1]).all()
        assert torch.equal(out_graph.draft_tokens, eager_tokens)
        # Target BF16 lm_head must remain completely unmodified.
        assert torch.equal(lm_head, lm_head_ref_copy)

@torch.no_grad()
def test_mtp_auto_vs_native_dense_activations_real_weights(mtp_bundle) -> None:
    """Default auto mode uses A16 on small MTP lanes and honors native_dense_activations=True."""
    from ignition.preparation.scratch import ScratchArena

    device = mtp_bundle["device"]
    cfg = mtp_bundle["config"]
    mtp_weights = mtp_bundle["mtp_weights"]
    tok_embeddings = mtp_bundle["tok_embeddings"]
    lm_head = mtp_bundle["lm_head"]

    pool_auto = MTPPool.allocate(4, device, head_dim=cfg.head_dim)
    pool_native = MTPPool.allocate(4, device, head_dim=cfg.head_dim)
    ws_auto = ScratchArena(device)
    ws_native = ScratchArena(device)

    with (
        PreparationSession(device=device, autotune=False) as sess_auto,
        PreparationSession(device=device, autotune=False) as sess_native,
    ):
        sess_native.native_dense_activations = True
        with (
            PreparedMistral5MTP(
                cfg,
                mtp_weights,
                tok_embeddings,
                lm_head,
                pool_auto,
                max_batch_size=4,
                max_prefill_tokens=64,
                prefill_compute_logits=False,
                max_pages_per_seq=4,
                session=sess_auto,
                workspace=ws_auto,
                name="m5.mtp.auto",
            ) as mtp_auto,
            PreparedMistral5MTP(
                cfg,
                mtp_weights,
                tok_embeddings,
                lm_head,
                pool_native,
                max_batch_size=4,
                max_prefill_tokens=64,
                prefill_compute_logits=False,
                max_pages_per_seq=4,
                session=sess_native,
                workspace=ws_native,
                name="m5.mtp.native",
            ) as mtp_native,
        ):
            sess_auto.freeze()
            ws_auto.finalize()
            ws_auto.freeze()
            sess_native.freeze()
            ws_native.finalize()
            ws_native.freeze()

            # Auto mode chooses A16 at M=4 and quantized at M=64 across MTP MXFP8 projections.
            for proj in (
                mtp_auto._decode.mtp_linear,
                mtp_auto._decode.qkv_proj,
                mtp_auto._decode.wo_proj,
                mtp_auto._decode.idx_wq_b,
                mtp_auto._decode.shared_mlp.w1,
                mtp_auto._decode.shared_mlp.w2,
            ):
                assert proj.activation_mode == "auto"
                assert proj.plan.prepared.selection.config.mode == "a16"
            assert mtp_auto._prefill.mtp_linear.plan.prepared.selection.config.mode == "quantized"

            # native_dense_activations=True promotes every MTP MXFP8 projection to quantized.
            for proj in (
                mtp_native._decode.mtp_linear,
                mtp_native._decode.qkv_proj,
                mtp_native._decode.wo_proj,
                mtp_native._decode.idx_wq_b,
                mtp_native._decode.shared_mlp.w1,
                mtp_native._decode.shared_mlp.w2,
                mtp_native._prefill.mtp_linear,
            ):
                assert proj.activation_mode == "quantized"
                assert proj.plan.prepared.selection.config.mode == "quantized"

            token_ids = torch.tensor([1, 512, 1024, 2048], dtype=torch.int64, device=device)
            hidden = _synthetic_target_hidden(tok_embeddings, token_ids, seed=202613)
            page_table = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device=device)
            mtp_auto.absorb(token_ids[:3], hidden[:3], page_table=page_table[0])
            mtp_native.absorb(token_ids[:3], hidden[:3], page_table=page_table[0])
            meta = MTPMetadata.for_decode_batch(torch.tensor([3], dtype=torch.int64, device=device), page_table)
            h_auto, l_auto, _ = mtp_auto.step(token_ids[3:4], hidden[3:4], meta)
            h_native, l_native, _ = mtp_native.step(token_ids[3:4], hidden[3:4], meta)
            assert l_auto is not None and l_native is not None
            assert F.cosine_similarity(h_auto.float().flatten(), h_native.float().flatten(), dim=0).item() > 0.997
            assert F.cosine_similarity(l_auto.float().flatten(), l_native.float().flatten(), dim=0).item() > 0.997


def test_mtp_lane_fused_idx_wq_b_mxfp8_synthetic_cuda() -> None:
    """Verify _MTPLane fuses LayerNorm+MXFP8 for idx_wq_b at rows>=29, preserves A16 at rows=4, and matches BF16."""
    from b12x.preparation import PreparationSession

    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.mistral5.config import Mistral5Config
    from hyperflare_recipes.recipes.mistral5.mlp import UngatedMLPWeights
    from hyperflare_recipes.recipes.mistral5.mtp import MTPPool, PreparedMistral5MTP
    from hyperflare_recipes.recipes.mistral5.weights import (
        DSAIndexerWeights,
        LatentMoEWeights,
        MTPWeights,
        RoutedMXFP4Weights,
        SparseMQAWeights,
        quantize_bf16_linear_as_mxfp8,
    )
    from ignition.preparation.scratch import ScratchArena

    device = torch.device("cuda")
    dim = 512
    head_dim = 256
    n_heads = 4
    n_kv_heads = 1
    q_size = n_heads * head_dim
    kv_size = n_kv_heads * head_dim
    latent_dim = 256
    moe_inter = 128
    shared_inter = 256
    num_experts = 8
    vocab = 64

    cfg = Mistral5Config.from_dict(
        {
            "dim": dim,
            "n_layers": 3,
            "head_dim": head_dim,
            "hidden_dim": shared_inter,
            "n_heads": n_heads,
            "n_kv_heads": n_kv_heads,
            "rope_theta": 10000.0,
            "norm_eps": 1e-5,
            "vocab_size": vocab,
            "tied_embeddings": False,
            "max_position_embeddings": 4096,
            "nope": "nope",
            "hybrid_layer_pattern": "M*E",
            "layer_naming_convention": "megatron",
            "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": 16.0,
            "unemb_logits_in_fp32": True,
            "gdp": {
                "n_qk_heads": 4,
                "n_v_heads": 4,
                "qk_head_dim": 64,
                "v_head_dim": 64,
                "conv_kernel_size": 4,
                "output_gate": "mamba2",
                "decay": {"activation": "softplus", "lower_bound": None},
                "num_householder": 3,
            },
            "dsa": {
                "n_heads": 4,
                "head_dim": 128,
                "rope_head_dim": 0,
                "topk": 2048,
                "match_nope": True,
                "ssmax_scaling": False,
                "norm_eps": 1e-6,
                "sharing": "off,full,off",
                "fp8_kv_cache": False,
                "fp8_indexer": True,
            },
            "moe": {
                "num_experts": num_experts,
                "num_experts_per_tok": 2,
                "num_expert_groups": 1,
                "num_expert_groups_per_tok": 1,
                "routed_scale": 1.0,
                "expert_hidden_dim": moe_inter,
                "num_shared_experts": 1,
                "expert_latent_dim": latent_dim,
                "expert_latent_rms_norm": True,
                "shortcut_moe_pos1": True,
                "experts_fake_quant": "mxfp4",
                "renorm_strategy": "NORMALIZED_SIGMOID",
                "use_load_balancing_bias": False,
                "router_bias_space": "score",
                "route_every_n": 1,
                "first_k_dense_replace": 0,
            },
            "residual": {
                "wide_residual": {
                    "num_residuals": 3,
                    "wide_embedding": False,
                    "write_init_scale": 0.01,
                    "retention": {"init": 0.999, "max_forget": 0.1},
                }
            },
            "mtp": {
                "n_layers": 1,
                "depth": 3,
                "target_activation_layers": "-1",
                "norm_strategy": "megatron",
                "is_moe": True,
                "nope": "nope",
                "shortcut_moe": True,
                "dsa": {
                    "n_heads": 4,
                    "head_dim": 128,
                    "rope_head_dim": 0,
                    "topk": 2048,
                    "match_nope": True,
                    "ssmax_scaling": False,
                    "norm_eps": 1e-6,
                    "fp8_kv_cache": False,
                    "fp8_indexer": True,
                },
            },
        }
    )
    assert cfg.mtp is not None and cfg.mtp.dsa is not None
    dsa_cfg = cfg.mtp.dsa

    torch.manual_seed(202606)
    wq_b_bf = torch.randn((dsa_cfg.n_heads * dsa_cfg.head_dim, dim), dtype=torch.bfloat16, device=device) * 0.04
    wq_b_mx = quantize_bf16_linear_as_mxfp8(wq_b_bf, allocate=None, rows_per_chunk=1024)

    shared_tensors = dict(
        wk_w=torch.randn((dsa_cfg.head_dim + dsa_cfg.n_heads, dim), dtype=torch.bfloat16, device=device) * 0.04,
        q_norm_w=torch.randn((dim,), dtype=torch.bfloat16, device=device) * 0.2 + 1.0,
        q_norm_b=torch.randn((dim,), dtype=torch.bfloat16, device=device) * 0.1,
        k_norm_w=torch.ones((dsa_cfg.head_dim,), dtype=torch.bfloat16, device=device),
        k_norm_b=torch.zeros((dsa_cfg.head_dim,), dtype=torch.bfloat16, device=device),
        qkv_proj=torch.randn((q_size + 2 * kv_size, dim), dtype=torch.bfloat16, device=device) * 0.04,
        wo=torch.randn((dim, q_size), dtype=torch.bfloat16, device=device) * 0.04,
        gate=torch.randn((num_experts, dim), dtype=torch.bfloat16, device=device) * 0.04,
        down=torch.randn((latent_dim, dim), dtype=torch.bfloat16, device=device) * 0.04,
        up=torch.randn((dim, latent_dim), dtype=torch.bfloat16, device=device) * 0.04,
        sw1=torch.randn((shared_inter, dim), dtype=torch.bfloat16, device=device) * 0.04,
        sw2=torch.randn((dim, shared_inter), dtype=torch.bfloat16, device=device) * 0.04,
        mtp_lin=torch.randn((dim, 2 * dim), dtype=torch.bfloat16, device=device) * 0.04,
    )

    def _make_weights(wq_b):
        idx_w = DSAIndexerWeights(
            wq_b=wq_b,
            wk_weights_proj=shared_tensors["wk_w"],
            q_input_norm_weight=shared_tensors["q_norm_w"],
            q_input_norm_bias=shared_tensors["q_norm_b"],
            k_norm_weight=shared_tensors["k_norm_w"],
            k_norm_bias=shared_tensors["k_norm_b"],
            head_dim=dsa_cfg.head_dim,
            n_heads=dsa_cfg.n_heads,
        )
        attn_w = SparseMQAWeights(
            qkv_proj=shared_tensors["qkv_proj"],
            wo=shared_tensors["wo"],
            indexer=idx_w,
            q_size=q_size,
            kv_size=kv_size,
            local_q_heads=n_heads,
        )
        routed = RoutedMXFP4Weights(
            w1_weight=torch.zeros((num_experts, moe_inter, latent_dim // 2), dtype=torch.uint8, device=device),
            w1_scale=torch.full((num_experts, moe_inter, latent_dim // 32), 127, dtype=torch.uint8, device=device),
            w2_weight=torch.zeros((num_experts, latent_dim, moe_inter // 2), dtype=torch.uint8, device=device),
            w2_scale=torch.full((num_experts, latent_dim, moe_inter // 32), 127, dtype=torch.uint8, device=device),
        )
        ffn_w = LatentMoEWeights(
            shortcut_read_logit=None,
            shortcut_norm=torch.ones((dim,), dtype=torch.bfloat16, device=device),
            gate=shared_tensors["gate"],
            router_biases=None,
            routed_expert_down_proj=shared_tensors["down"],
            routed_expert_norm=torch.ones((latent_dim,), dtype=torch.bfloat16, device=device),
            routed_expert_up_proj=shared_tensors["up"],
            experts=routed,
            shared_experts=UngatedMLPWeights(w1=shared_tensors["sw1"], w2=shared_tensors["sw2"]),
        )
        return MTPWeights(
            norm_e=torch.ones((dim,), dtype=torch.bfloat16, device=device),
            norm_h=torch.ones((dim,), dtype=torch.bfloat16, device=device),
            linear=shared_tensors["mtp_lin"],
            norm=torch.ones((dim,), dtype=torch.bfloat16, device=device),
            attention_norm=torch.ones((dim,), dtype=torch.bfloat16, device=device),
            attention=attn_w,
            ffn_norm=torch.ones((dim,), dtype=torch.bfloat16, device=device),
            ffn=ffn_w,
        )

    tok_emb = torch.randn((vocab, dim), dtype=torch.bfloat16, device=device) * 0.2
    w_bf = _make_weights(wq_b_bf)
    w_mx = _make_weights(wq_b_mx)
    shard = TensorParallelShard(rank=0, world_size=1)

    pool_bf = MTPPool.allocate(4, device, head_dim=head_dim)
    pool_mx = MTPPool.allocate(4, device, head_dim=head_dim)
    ws = ScratchArena(device)
    ws.reserve(32 << 20)

    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        mtp_bf = PreparedMistral5MTP(
            cfg, w_bf, tok_emb, None, pool_bf,
            max_batch_size=32, decode_batch_capacities=(4, 32), max_prefill_tokens=32,
            prefill_cache_only=False, prefill_compute_logits=False, max_pages_per_seq=4,
            shard=shard, session=session, workspace=ws, activation_mode="auto", name="t.mtp_bf",
        )
        mtp_mx = PreparedMistral5MTP(
            cfg, w_mx, tok_emb, None, pool_mx,
            max_batch_size=32, decode_batch_capacities=(4, 32), max_prefill_tokens=32,
            prefill_cache_only=False, prefill_compute_logits=False, max_pages_per_seq=4,
            shard=shard, session=session, workspace=ws, activation_mode="auto", name="t.mtp_mx",
        )
        lane_a16 = mtp_mx._decode_lanes[4]
        lane_bf = mtp_bf._prefill
        lane_mx = mtp_mx._prefill
        assert not lane_a16._fuse_idx_wq_b_mxfp8
        assert lane_a16.q_idx_in is not None and lane_a16.q_idx_mx is None
        assert lane_mx._fuse_idx_wq_b_mxfp8
        assert lane_mx.q_idx_in is None and lane_mx.q_idx_mx is not None
        assert lane_mx.idx_wq_b.activation_mode == "quantized"
        disp_ids = {id(t) for t in lane_mx.disposable_tensors()}
        assert {id(lane_mx.q_idx_mx.values), id(lane_mx.q_idx_mx.scale_rows), id(lane_mx.q_idx_mx.scale_mma)} <= disp_ids

        session.freeze()
        ws.finalize()
        ws.freeze()

        tids = torch.arange(32, dtype=torch.int64, device=device) % vocab
        hidden = torch.randn((32, dim), dtype=torch.bfloat16, device=device) * 0.5
        for lane in (lane_bf, lane_mx):
            lane.token_ids.copy_(tids)
            lane.input_hidden.copy_(hidden)
            lane.metadata.page_table.fill_(-1)
            lane.metadata.page_table[0, 0] = 0
            lane.metadata.indexer_page_table.fill_(-1)
            lane.metadata.indexer_page_table[0, 0] = 0
            lane.metadata.slot_mapping.copy_(torch.arange(32, dtype=torch.int64, device=device))
            lane.metadata.positions.copy_(torch.arange(32, dtype=torch.int64, device=device))
            lane.metadata.cache_lengths.copy_(torch.arange(1, 33, dtype=torch.int32, device=device))
            lane.metadata.request_ids.zero_()

        lane_mx.q_idx.fill_(float("nan"))
        lane_mx.q_idx_mx.values.view(torch.uint8).fill_(0xA5)
        lane_mx.q_idx_mx.scale_rows.fill_(0xA5)
        lane_mx.q_idx_mx.scale_mma.fill_(0xA5)
        lane_bf.run_full(compute_logits=False)
        lane_mx.run_full(compute_logits=False)
        torch.cuda.synchronize()

        assert torch.isfinite(lane_mx.q_idx).all()
        assert not (lane_mx.q_idx_mx.scale_mma == 0xA5).any()
        cos_q = F.cosine_similarity(lane_bf.q_idx.float().flatten(), lane_mx.q_idx.float().flatten(), dim=0).item()
        cos_out = F.cosine_similarity(lane_bf.output_hidden.float().flatten(), lane_mx.output_hidden.float().flatten(), dim=0).item()
        assert cos_q > 0.996, f"MTP fused idx_wq_b q_idx cosine {cos_q:.6f} <= 0.996"
        assert cos_out > 0.996, f"MTP fused idx_wq_b output_hidden cosine {cos_out:.6f} <= 0.996"
