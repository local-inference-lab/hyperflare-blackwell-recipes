# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contracts and GB300 end-to-end verification for the Amazon Ergo SM103 Parallax recipe."""

import json
import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from hyperflare_recipes.components.ergo_qk_norm_rope import precompute_ergo_cos_sin
from hyperflare_recipes.components.ergo_residual_norm import precompute_residual_coefficients
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.sm103_router import (
    SM103RouterWorkspace,
    declare_sm103_router_plans,
    sm103_router_splits,
)
from hyperflare_recipes.recipes import aliases
from hyperflare_recipes.recipes.ergo_parallax.bootstrap import PreparationConfig, prepare
from hyperflare_recipes.recipes.ergo_parallax.config import DSparkConfig, ErgoSM103Config, ModelConfig, PAGE_TOKENS
from hyperflare_recipes.recipes.ergo_parallax.decoder import PreparedErgoDecoder, Scratch
from hyperflare_recipes.recipes.ergo_parallax.frontend import prepare_frontend, runtime_assets
from hyperflare_recipes.recipes.ergo_parallax.pool import ContinuationPool, continuation_layout, page_bytes
from hyperflare_recipes.recipes.ergo_parallax.recipe import (
    RECIPE,
    ErgoParameters,
    _DSPARK_PAGE_BYTES,
    _DSPARK_ROW_BYTES,
    _GLOBAL_PAGE_BYTES,
    _PLAIN_ROW_BYTES,
)
from hyperflare_recipes.recipes.ergo_parallax.weights import ModelWeights
try:
    from ignition.parameters import SpeculationParameters as _SpeculationCfg
except ModuleNotFoundError:
    from ignition.declaration import Speculation as _SpeculationCfg

ERGO_CHECKPOINT = Path("/data/checkpoints/Ergo")
ERGO_DSPARK = Path("/data/checkpoints/Ergo-dspark")

_FP4_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)

_CUDA_MARK = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned SM103 GPU",
)


@pytest.fixture(scope="session")
def megamoe_core_storage():
    from ignition.preparation.core_storage import CoreStorage

    storage = CoreStorage()
    with storage:
        torch.cuda.set_device(0)
        yield storage
    storage.close()


def _require_sm103() -> torch.device:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires SM103")
    return torch.device("cuda", 0)


def _require_checkpoints() -> None:
    if not (ERGO_CHECKPOINT / "config.json").is_file() or not (ERGO_DSPARK / "config.json").is_file():
        pytest.skip("requires local /data/checkpoints/Ergo and /data/checkpoints/Ergo-dspark")


def _kernel_cache(tmp_path: Path) -> Path:
    cache = os.environ.get("FLARE_TEST_KERNEL_CACHE")
    return Path(cache) if cache else tmp_path


def _calc_diff(x: torch.Tensor, y: torch.Tensor) -> float:
    x_f, y_f = x.double(), y.double()
    denom = (x_f * x_f + y_f * y_f).sum().item()
    if denom == 0.0:
        return 0.0
    return float(1.0 - 2.0 * (x_f * y_f).sum().item() / denom)


def _dequant_mxfp4_expert(w_packed_u8: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    lut = _FP4_LUT.to(w_packed_u8.device)
    lo = lut[(w_packed_u8 & 0x0F).to(torch.int64)]
    hi = lut[((w_packed_u8 >> 4) & 0x0F).to(torch.int64)]
    vals = torch.stack((lo, hi), dim=-1).reshape(w_packed_u8.shape[0], -1)
    scales = torch.pow(2.0, scale_u8.to(torch.float32) - 127.0)
    return (vals.view(w_packed_u8.shape[0], -1, 32) * scales.unsqueeze(-1)).reshape(w_packed_u8.shape[0], -1).to(torch.bfloat16)


def test_ergo_recipe_registration_config_pool_and_frontend(tmp_path):
    assert "ergo-parallax" in aliases()
    assert RECIPE.name == "ergo_parallax"
    assert RECIPE.checkpoints[0].alias == "ergo-parallax"
    assert RECIPE.context == 1_048_576
    assert RECIPE.page_tokens == 128

    _require_checkpoints()
    cfg = ModelConfig.load(ERGO_CHECKPOINT, draft_checkpoint=ERGO_DSPARK)
    assert cfg.layers == 64
    assert cfg.dense_layers == 1
    assert sum(1 for i in range(cfg.layers) if cfg.is_global_layer(i)) == 16
    assert sum(1 for i in range(cfg.layers) if cfg.is_sliding_layer(i)) == 48
    assert cfg.is_sliding_layer(0) and cfg.is_sliding_layer(1) and cfg.is_sliding_layer(2) and cfg.is_global_layer(3)
    assert cfg.draft is not None
    assert cfg.draft.layers == 5
    assert cfg.draft.block_size == 8
    assert cfg.draft.noise_token == 4
    assert cfg.draft.target_layers == (1, 16, 31, 46, 61)
    assert cfg.draft.markov_rank == 256
    assert cfg.draft.has_confidence_head

    # Verify exact KV page sizes (4 MiB plain, 6.5 MiB with BF16 paged DSpark) and continuation row sizes.
    shard = TensorParallelShard(0, 1)
    assert page_bytes(cfg, shard, dspark=False) == _GLOBAL_PAGE_BYTES == 4 * 1024 * 1024
    assert page_bytes(cfg, shard, dspark=True) == _DSPARK_PAGE_BYTES == 6_815_744
    plain_layout = continuation_layout(cfg, shard, dspark=False)
    dspark_layout = continuation_layout(cfg, shard, dspark=True)
    assert plain_layout.row_bytes == _PLAIN_ROW_BYTES
    assert dspark_layout.row_bytes == _DSPARK_ROW_BYTES

    sm103 = ErgoSM103Config.uniform(cfg)
    sm103.validate_model(cfg)
    assert len(sm103.placements) == 63
    assert sm103.host_lane_clusters == 6
    assert sm103.online_mxfp8 is True
    assert sm103.stream_overlap is True
    assert sm103.urgent_lookahead is False
    with pytest.raises(ValueError, match="urgent_lookahead is unsupported"):
        ErgoSM103Config.uniform(cfg, urgent_lookahead=True)
    sm103_path = tmp_path / "sm103.json"
    sm103_path.write_text(json.dumps(sm103.to_dict()))
    assert ErgoSM103Config.load(sm103_path) == sm103

    cal_split = ErgoSM103Config.calibrated(split_tier=True)
    cal_split.validate_model(cfg)
    assert cal_split.split_tier is True
    assert cal_split.split_scale_max_clamp_delta == 1
    assert cal_split.split_scale_max_clamped_scales == 8
    assert cal_split.dynamic_mover is None
    assert cal_split.inline_csf is False
    assert cal_split.host_lane_clusters == 6
    assert cal_split.nvfp4_shared is True
    assert cal_split.nvfp4_dspark_mlp is False
    assert len(cal_split.hbm_down_by_layer) == 63
    total_up = sum(len(pl.hbm) for _, pl in cal_split.placements)
    total_dn = sum(cal_split.hbm_down_for(name) for name, _ in cal_split.placements)
    assert total_up + sum(len(pl.host) for _, pl in cal_split.placements) == 63 * 256
    assert total_up * 17 + total_dn * 16 <= 208 * 1024
    assert all(len(pl.hbm) >= 128 and 0 <= cal_split.hbm_down_for(name) <= len(pl.hbm) for name, pl in cal_split.placements)
    cal_split_path = tmp_path / "sm103_split.json"
    cal_split_path.write_text(json.dumps(cal_split.to_dict()))
    assert ErgoSM103Config.load(cal_split_path) == cal_split

    cal = ErgoSM103Config.calibrated(split_tier=False)
    cal.validate_model(cfg)
    assert cal.urgent_lookahead is False
    assert sum(len(pl.hbm) for _, pl in cal.placements) == 63 * 102
    assert sum(len(pl.host) for _, pl in cal.placements) == 63 * 208

    fe = prepare_frontend(ERGO_CHECKPOINT, eos_token_ids=[1, 248])
    assert fe["eos_token_ids"] == [1, 248]
    assets = runtime_assets(ERGO_CHECKPOINT)
    assert set(assets) == {"tokenizer", "chat_template"}
    assert all(len(v["sha256"]) == 64 for v in assets.values())


@_CUDA_MARK
def test_ergo_4layer_prefill_and_decode_parity_on_gb300(tmp_path, megamoe_core_storage):
    """Verify real Ergo layers 0..3 (dense + 2 local MoE + 1 global NoPE MoE) against naive PyTorch."""
    device = _require_sm103()
    _require_checkpoints()
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from safetensors import safe_open

    cache = _kernel_cache(tmp_path)
    cfg = ModelConfig.load(ERGO_CHECKPOINT)
    sm103 = ErgoSM103Config.uniform(
        cfg, hbm_experts_per_layer=8, inline_csf=True, host_embed_tokens=True
    )
    shard = TensorParallelShard(0, 1)
    weights = ModelWeights.load(
        ERGO_CHECKPOINT,
        device,
        sm103=sm103,
        max_capacity=64,
        kernel_cache=cache,
        storage=megamoe_core_storage,
        dspark=False,
        max_layers=4,
    )
    try:
        assert weights.embedding.dtype == torch.bfloat16
        assert weights.mapped_host_bytes > 4 * (1 << 30)  # Grace BF16 embeddings + 3 MoE layers
        pool = ContinuationPool.allocate(
            cfg, shard, slots=2, pages=4, device=device, storage=megamoe_core_storage,
            maximum_pages=4, maximum_rows=2, dspark=False,
        )
        cos_sin = precompute_ergo_cos_sin(1024, head_dim=128, rope_theta=1_000_000.0, device=device)

        prompt_tokens = torch.tensor([2, 123, 456, 789, 1024, 2048, 4096, 8192], dtype=torch.int64, device=device)
        decode_token = torch.tensor([512], dtype=torch.int64, device=device)

        with RecordedPreparationSession(
            device=device,
            checkpoint="ergo-4layer-parity",
            workload_schema="ergo-sm103-4layer",
            numerical_policy="default",
            compile_workers=1,
            autotune_effort="off",
        ) as session:
            arena = ScratchArena(device, overlap=sm103.stream_overlap)
            session.register_scratch(arena)
            router_ws = SM103RouterWorkspace(
                max_rows=64, max_experts=cfg.num_experts, splits=sm103_router_splits(cfg.hidden_size), device=device
            )
            aux_stream = torch.cuda.Stream(device=device, priority=-1)
            router_plans, router_handles = declare_sm103_router_plans(
                (1, 8),
                experts=cfg.num_experts,
                hidden=cfg.hidden_size,
                top_k=cfg.top_k,
                workspace=router_ws,
                kernel_cache=cache,
                device=device,
                session=session,
                name="ergo4.router",
                scoring="sigmoid",
            )
            prefill_meta = Metadata.allocate(8, 1, 4, device)
            prefill_scratch = Scratch.allocate(cfg, shard, 8, 1, device)
            prefill_dec = PreparedErgoDecoder(
                weights, None, prefill_scratch, prefill_meta, pool,
                mode="prefill", session=session, name="ergo4.prefill", workspace=arena,
                cos_sin_cache=cos_sin, router_workspace=router_ws,
                aux_stream_handle=int(aux_stream.cuda_stream),
                router_handles=router_handles,
            )
            decode_meta = Metadata.allocate(1, 1, 4, device)
            decode_scratch = Scratch.allocate(cfg, shard, 1, 1, device)
            decode_dec = PreparedErgoDecoder(
                weights, None, decode_scratch, decode_meta, pool,
                mode="decode", session=session, name="ergo4.decode", workspace=arena,
                cos_sin_cache=cos_sin, router_workspace=router_ws,
                aux_stream_handle=int(aux_stream.cuda_stream),
                router_handles=router_handles,
            )
            session.tune()

        pool.clear_for_preparation()
        page_table = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device=device)
        live = torch.tensor([1], dtype=torch.int32, device=device)
        states = torch.tensor([0], dtype=torch.int32, device=device)

        m_pre = Metadata.pack(
            torch.tensor([0], dtype=torch.int64, device=device),
            torch.tensor([8], dtype=torch.int32, device=device),
            states, page_table, prompt_tokens.view(1, 8), live,
            token_capacity=8, sample_count=1,
        )
        m_pre.sample_indices.fill_(7)
        _, prefill_logits, _, _ = prefill_dec(m_pre)

        m_dec = Metadata.pack(
            torch.tensor([8], dtype=torch.int64, device=device),
            torch.tensor([1], dtype=torch.int32, device=device),
            states, page_table, decode_token.view(1, 1), live,
            token_capacity=1, sample_count=1,
        )
        _, decode_logits, _, _ = decode_dec(m_dec)
        torch.cuda.synchronize(device)

        # Pure-PyTorch reference over the same 9 tokens through real checkpoint layers 0..3.
        all_tokens = torch.cat((prompt_tokens, decode_token), dim=0)  # [9]
        T = all_tokens.numel()
        positions = torch.arange(T, dtype=torch.int64, device=device)
        residual = weights.embedding[all_tokens].float()  # [9, 8192]
        eps = cfg.rms_norm_eps

        def rms(x, w):
            return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * w

        hidden = rms(residual, weights.layers[0].attention_norm).to(torch.bfloat16)
        weight_map = json.loads((ERGO_CHECKPOINT / "model.safetensors.index.json").read_text())["weight_map"]
        causal_mask = torch.triu(torch.full((T, T), float("-inf"), device=device), diagonal=1)

        def load_bf16(key: str) -> torch.Tensor:
            with safe_open(ERGO_CHECKPOINT / weight_map[key], framework="pt", device="cpu") as sf:
                return sf.get_tensor(key).to(dtype=torch.bfloat16, device=device)

        for idx in range(4):
            lw = weights.layers[idx]
            wqkv_ref = load_bf16(f"layers.{idx}.attention.wqkv.weight")
            wo_ref = load_bf16(f"layers.{idx}.attention.wo.weight")
            qkv = F.linear(hidden, wqkv_ref)
            q = qkv[:, :64 * 128].view(T, 64, 128).float()
            k = qkv[:, 64 * 128:72 * 128].view(T, 8, 128).float()
            v = qkv[:, 72 * 128:].view(T, 8, 128)
            q = rms(q, lw.q_norm).to(torch.bfloat16)
            k = rms(k, lw.k_norm).to(torch.bfloat16)
            if not cfg.is_global_layer(idx):
                cs = cos_sin[positions]
                c_cos, c_sin = cs[:, :64][:, None, :], cs[:, 64:][:, None, :]
                for name_t, t_val in (("q", q), ("k", k)):
                    f32 = t_val.float()
                    x0, x1 = f32[..., 0::2], f32[..., 1::2]
                    rot = torch.stack((x0 * c_cos - x1 * c_sin, x1 * c_cos + x0 * c_sin), dim=-1).reshape_as(f32).to(torch.bfloat16)
                    if name_t == "q":
                        q = rot
                    else:
                        k = rot
            # Standard causal GQA attention (T=9 < W=512 so local and global masks match).
            k_exp = k.repeat_interleave(8, dim=1)  # [T, 64, 128]
            v_exp = v.repeat_interleave(8, dim=1)
            scores = torch.einsum("thd,shd->hts", q.float(), k_exp.float()) * (128.0 ** -0.5) + causal_mask[:, None, :].transpose(0, 1)
            probs_attn = torch.softmax(scores, dim=-1)
            attn_out = torch.einsum("hts,shd->thd", probs_attn, v_exp.float()).to(torch.bfloat16).reshape(T, 8192)
            attn_out = F.linear(attn_out, wo_ref)

            # Attention sandwich norm + gated residual.
            b_norm = rms(attn_out.float(), lw.post_attention_norm)
            residual = lw.post_attention_bc * b_norm + lw.post_attention_rc * residual
            ffn_in = rms(residual, lw.ffn_norm).to(torch.bfloat16)

            if idx == 0:
                dense_up_ref = load_bf16("layers.0.feed_forward.up.weight")
                dense_down_ref = load_bf16("layers.0.feed_forward.down.weight")
                h_d = F.relu(F.linear(ffn_in, dense_up_ref).float()).square().to(torch.bfloat16)
                ffn_out = F.linear(h_d, dense_down_ref)
                comb = ffn_out.float()
            else:
                logits_r = ffn_in.float() @ lw.gate_weight.float().T
                u = torch.sigmoid(logits_r)
                topk = torch.topk(u + lw.router_bias[None, :], 8, dim=-1).indices
                rw = torch.gather(u, 1, topk)
                rw = rw / (rw.sum(dim=-1, keepdim=True) + 1e-20) * cfg.routed_scaling_factor
                shard_file = ERGO_CHECKPOINT / weight_map[f"layers.{idx}.feed_forward.up_proj"]
                active_e = sorted(set(topk.cpu().reshape(-1).tolist()))
                with safe_open(shard_file, framework="pt", device="cpu") as sf:
                    up_w = sf.get_tensor(f"layers.{idx}.feed_forward.up_proj")
                    up_s = sf.get_tensor(f"layers.{idx}.feed_forward.up_proj_scale")
                    dn_w = sf.get_tensor(f"layers.{idx}.feed_forward.down_proj")
                    dn_s = sf.get_tensor(f"layers.{idx}.feed_forward.down_proj_scale")
                    enorm = sf.get_tensor(f"layers.{idx}.feed_forward.expert_output_norm.scale").float().to(device)
                    sh_up_ref = sf.get_tensor(f"layers.{idx}.feed_forward.shared_up_proj").T.contiguous().to(dtype=torch.bfloat16, device=device)
                    sh_dn_ref = sf.get_tensor(f"layers.{idx}.feed_forward.shared_down_proj").T.contiguous().to(dtype=torch.bfloat16, device=device)
                deq_u = {e: _dequant_mxfp4_expert(up_w[e].to(device), up_s[e].to(device)) for e in active_e}
                deq_d = {e: _dequant_mxfp4_expert(dn_w[e].to(device), dn_s[e].to(device)) for e in active_e}
                routed_f = torch.zeros((T, 8192), dtype=torch.float32, device=device)
                for t_i in range(T):
                    xt = ffn_in[t_i:t_i + 1]
                    for k_i in range(8):
                        e = int(topk[t_i, k_i].item())
                        w_k = float(rw[t_i, k_i].item())
                        h_e = F.relu(F.linear(xt, deq_u[e]).float()).square().to(torch.bfloat16)
                        y_e = F.linear(h_e, deq_d[e]).float()
                        y_n = rms(y_e, enorm[e]).to(torch.bfloat16)
                        routed_f[t_i] += y_n.squeeze(0).float() * w_k
                routed_bf16 = routed_f.to(torch.bfloat16)
                sh_h = F.relu(F.linear(ffn_in, sh_up_ref).float()).square().to(torch.bfloat16)
                sh_out = F.linear(sh_h, sh_dn_ref)
                sh_norm = rms(sh_out.float(), lw.shared_scale).to(torch.bfloat16).float()
                comb = (routed_bf16.float() + sh_norm).to(torch.bfloat16).float()

            comb_norm = rms(comb, lw.post_ffn_norm)
            residual = lw.post_ffn_bc * comb_norm + lw.post_ffn_rc * residual
            next_w = weights.layers[idx + 1].attention_norm if idx + 1 < 4 else weights.norm
            hidden = rms(residual, next_w).to(torch.bfloat16)

        head_ref = load_bf16("output.weight")
        ref_prefill_logits = F.linear(hidden[7:8], head_ref)
        ref_decode_logits = F.linear(hidden[8:9], head_ref)

        pre_diff = _calc_diff(prefill_logits, ref_prefill_logits)
        dec_diff = _calc_diff(decode_logits, ref_decode_logits)
        assert pre_diff < 0.005, f"4-layer prefill logits calc_diff too high: {pre_diff}"
        assert dec_diff < 0.005, f"4-layer decode logits calc_diff too high: {dec_diff}"
        assert int(prefill_logits.argmax(-1).item()) == int(ref_prefill_logits.argmax(-1).item())
        assert int(decode_logits.argmax(-1).item()) == int(ref_decode_logits.argmax(-1).item())
        del router_plans
    finally:
        weights.close_host_regions()


@_CUDA_MARK
def test_ergo_bootstrap_prepare_with_dspark_and_graph_capture_on_gb300(tmp_path, megamoe_core_storage):
    """End-to-end prepare() smoke test covering graph capture, mover worker capture, and Ergo-dspark."""
    _require_sm103()
    _require_checkpoints()
    cache = _kernel_cache(tmp_path)
    spec_kwargs = dict(draft_tokens=7, token_capacity=8, packed_verification=True, graph_budget=16)
    if "max_draft_tokens" in getattr(_SpeculationCfg, "__dataclass_fields__", ()):
        spec_kwargs["max_draft_tokens"] = 7
    params = ErgoParameters(
        max_concurrency=1,
        prefill_chunk=64,
        speculation=_SpeculationCfg(**spec_kwargs),
        sm103_split_tier=False,
        sm103_hbm_experts=8,
        sm103_host_lane_clusters=6,
        sm103_inline_csf=True,
        sm103_host_embed_tokens=True,
        sm103_nvfp4_shared=False,
        sm103_nvfp4_dspark_mlp=False,
        compiled_forwards=False,
        compile_workers=1,
        autotune_effort="off",
        draft_checkpoint=str(ERGO_DSPARK),
    )
    config = PreparationConfig(
        parameters=params,
        devices=(0,),
        context=4096,
        snapshot_budget_bytes=512 << 20,
        headroom_bytes=256 << 20,
        kernel_cache=cache,
        retain_graphs=True,
        draft_checkpoint=str(ERGO_DSPARK),
        max_layers=4,
    )
    prepared = prepare(ERGO_CHECKPOINT, config, core_storage=megamoe_core_storage)
    try:
        assert prepared.graphs
        assert any(sig.kind == "prefill" for sig in prepared.signatures.values())
        assert any(sig.kind == "speculative" for sig in prepared.signatures.values())
        assert any(sig.confidence_width == 7 for sig in prepared.signatures.values())
        assert "proposal_confidence" in prepared.buffers
        assert "speculative_prefix_limits" in prepared.buffers
        assert prepared.server_config["model_contract"]["vocabulary"] == 262144
        assert prepared.server_config["page_tokens"] == PAGE_TOKENS
        assert prepared.memory_report["page_bytes"] == _DSPARK_PAGE_BYTES
        assert prepared.persistent_workers
    finally:
        for res in prepared.resources:
            if hasattr(res, "close_host_regions"):
                res.close_host_regions()


@_CUDA_MARK
def test_ergo_4layer_split_tier_parity_and_compiled_capture_on_gb300(tmp_path, megamoe_core_storage):
    """Verify split-tier sparse ReLU2 MoE + NVFP4 shared + NVFP4 DSpark parity and compile_decoder capture on GB300."""
    device = _require_sm103()
    _require_checkpoints()
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from safetensors import safe_open

    cache = _kernel_cache(tmp_path)
    cfg = ModelConfig.load(ERGO_CHECKPOINT)
    sm103 = ErgoSM103Config.uniform(
        cfg,
        hbm_experts_per_layer=185,
        hbm_down_experts=15,
        host_lane_clusters=6,
        inline_csf=False,
        host_embed_tokens=True,
        split_tier=True,
        nvfp4_shared=True,
        nvfp4_dspark_mlp=False,
    )
    shard = TensorParallelShard(0, 1)
    weights = ModelWeights.load(
        ERGO_CHECKPOINT,
        device,
        sm103=sm103,
        max_capacity=64,
        kernel_cache=cache,
        storage=megamoe_core_storage,
        dspark=False,
        max_layers=4,
    )
    try:
        assert weights.mover is None
        assert weights.layers[1].experts.split_down is not None
        assert weights.layers[1].experts.shared is None
        assert weights.layers[1].shared_up is not None
        assert weights.layers[1].shared_down is not None
        pool = ContinuationPool.allocate(
            cfg, shard, slots=2, pages=4, device=device, storage=megamoe_core_storage,
            maximum_pages=4, maximum_rows=2, dspark=False,
        )
        cos_sin = precompute_ergo_cos_sin(1024, head_dim=128, rope_theta=1_000_000.0, device=device)
        prompt_tokens = torch.tensor([2, 123, 456, 789, 1024, 2048, 4096, 8192], dtype=torch.int64, device=device)
        decode_token = torch.tensor([512], dtype=torch.int64, device=device)

        with RecordedPreparationSession(
            device=device,
            checkpoint="ergo-4layer-split-parity",
            workload_schema="ergo-sm103-4layer-split",
            numerical_policy="default",
            compile_workers=1,
            autotune_effort="off",
        ) as session:
            arena = ScratchArena(device, overlap=sm103.stream_overlap)
            session.register_scratch(arena)
            router_ws = SM103RouterWorkspace(
                max_rows=64, max_experts=cfg.num_experts, splits=sm103_router_splits(cfg.hidden_size), device=device
            )
            router_plans, router_handles = declare_sm103_router_plans(
                (1, 8, 64),
                experts=cfg.num_experts,
                hidden=cfg.hidden_size,
                top_k=cfg.top_k,
                workspace=router_ws,
                kernel_cache=cache,
                device=device,
                session=session,
                name="ergo4split.router",
                scoring="sigmoid",
            )
            prefill64_meta = Metadata.allocate(64, 1, 4, device)
            prefill64_scratch = Scratch.allocate(cfg, shard, 64, 1, device)
            prefill64_dec = PreparedErgoDecoder(
                weights, None, prefill64_scratch, prefill64_meta, pool,
                mode="prefill", session=session, name="ergo4split.prefill64", workspace=arena,
                cos_sin_cache=cos_sin, router_workspace=router_ws, router_handles=router_handles,
            )
            prefill8_meta = Metadata.allocate(8, 1, 4, device)
            prefill8_scratch = Scratch.allocate(cfg, shard, 8, 1, device)
            prefill8_dec = PreparedErgoDecoder(
                weights, None, prefill8_scratch, prefill8_meta, pool,
                mode="prefill", session=session, name="ergo4split.prefill8", workspace=arena,
                cos_sin_cache=cos_sin, router_workspace=router_ws, router_handles=router_handles,
            )
            decode_meta = Metadata.allocate(1, 1, 4, device)
            decode_scratch = Scratch.allocate(cfg, shard, 1, 1, device)
            decode_dec = PreparedErgoDecoder(
                weights, None, decode_scratch, decode_meta, pool,
                mode="decode", session=session, name="ergo4split.decode", workspace=arena,
                cos_sin_cache=cos_sin, router_workspace=router_ws, router_handles=router_handles,
            )
            session.tune()

        pool.clear_for_preparation()
        page_table = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device=device)
        live = torch.tensor([1], dtype=torch.int32, device=device)
        states = torch.tensor([0], dtype=torch.int32, device=device)

        # Exercise prefill T=64 (dense_act_val -> run_prefill_down path) on the same 8 live tokens padded to 64.
        m_pre64 = Metadata.pack(
            torch.tensor([0], dtype=torch.int64, device=device),
            torch.tensor([8], dtype=torch.int32, device=device),
            states, page_table, prompt_tokens.view(1, 8), live,
            token_capacity=64, sample_count=1,
        )
        m_pre64.sample_indices.fill_(7)
        _, prefill64_logits, _, _ = prefill64_dec(m_pre64)

        pool.clear_for_preparation()
        m_pre8 = Metadata.pack(
            torch.tensor([0], dtype=torch.int64, device=device),
            torch.tensor([8], dtype=torch.int32, device=device),
            states, page_table, prompt_tokens.view(1, 8), live,
            token_capacity=8, sample_count=1,
        )
        m_pre8.sample_indices.fill_(7)
        _, prefill8_logits, _, _ = prefill8_dec(m_pre8)

        m_dec = Metadata.pack(
            torch.tensor([8], dtype=torch.int64, device=device),
            torch.tensor([1], dtype=torch.int32, device=device),
            states, page_table, decode_token.view(1, 1), live,
            token_capacity=1, sample_count=1,
        )
        _, decode_logits, _, _ = decode_dec(m_dec)
        torch.cuda.synchronize(device)

        # Pure-PyTorch reference over the same 9 tokens through real checkpoint layers 0..3.
        all_tokens = torch.cat((prompt_tokens, decode_token), dim=0)
        T = all_tokens.numel()
        positions = torch.arange(T, dtype=torch.int64, device=device)
        residual = weights.embedding[all_tokens].float()
        eps = cfg.rms_norm_eps

        def rms(x, w):
            return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * w

        hidden = rms(residual, weights.layers[0].attention_norm).to(torch.bfloat16)
        weight_map = json.loads((ERGO_CHECKPOINT / "model.safetensors.index.json").read_text())["weight_map"]
        causal_mask = torch.triu(torch.full((T, T), float("-inf"), device=device), diagonal=1)

        def load_bf16(key: str) -> torch.Tensor:
            with safe_open(ERGO_CHECKPOINT / weight_map[key], framework="pt", device="cpu") as sf:
                return sf.get_tensor(key).to(dtype=torch.bfloat16, device=device)

        for idx in range(4):
            lw = weights.layers[idx]
            wqkv_ref = load_bf16(f"layers.{idx}.attention.wqkv.weight")
            wo_ref = load_bf16(f"layers.{idx}.attention.wo.weight")
            qkv = F.linear(hidden, wqkv_ref)
            q = qkv[:, :64 * 128].view(T, 64, 128).float()
            k = qkv[:, 64 * 128:72 * 128].view(T, 8, 128).float()
            v = qkv[:, 72 * 128:].view(T, 8, 128)
            q = rms(q, lw.q_norm).to(torch.bfloat16)
            k = rms(k, lw.k_norm).to(torch.bfloat16)
            if not cfg.is_global_layer(idx):
                cs = cos_sin[positions]
                c_cos, c_sin = cs[:, :64][:, None, :], cs[:, 64:][:, None, :]
                for name_t, t_val in (("q", q), ("k", k)):
                    f32 = t_val.float()
                    x0, x1 = f32[..., 0::2], f32[..., 1::2]
                    rot = torch.stack((x0 * c_cos - x1 * c_sin, x1 * c_cos + x0 * c_sin), dim=-1).reshape_as(f32).to(torch.bfloat16)
                    if name_t == "q":
                        q = rot
                    else:
                        k = rot
            k_exp = k.repeat_interleave(8, dim=1)
            v_exp = v.repeat_interleave(8, dim=1)
            scores = torch.einsum("thd,shd->hts", q.float(), k_exp.float()) * (128.0 ** -0.5) + causal_mask[:, None, :].transpose(0, 1)
            probs_attn = torch.softmax(scores, dim=-1)
            attn_out = torch.einsum("hts,shd->thd", probs_attn, v_exp.float()).to(torch.bfloat16).reshape(T, 8192)
            attn_out = F.linear(attn_out, wo_ref)
            b_norm = rms(attn_out.float(), lw.post_attention_norm)
            residual = lw.post_attention_bc * b_norm + lw.post_attention_rc * residual
            ffn_in = rms(residual, lw.ffn_norm).to(torch.bfloat16)
            if idx == 0:
                h_d = F.relu(F.linear(ffn_in, load_bf16("layers.0.feed_forward.up.weight")).float()).square().to(torch.bfloat16)
                comb = F.linear(h_d, load_bf16("layers.0.feed_forward.down.weight")).float()
            else:
                logits_r = ffn_in.float() @ lw.gate_weight.float().T
                u = torch.sigmoid(logits_r)
                topk = torch.topk(u + lw.router_bias[None, :], 8, dim=-1).indices
                rw = torch.gather(u, 1, topk)
                rw = rw / (rw.sum(dim=-1, keepdim=True) + 1e-20) * cfg.routed_scaling_factor
                shard_file = ERGO_CHECKPOINT / weight_map[f"layers.{idx}.feed_forward.up_proj"]
                active_e = sorted(set(topk.cpu().reshape(-1).tolist()))
                with safe_open(shard_file, framework="pt", device="cpu") as sf:
                    up_w = sf.get_tensor(f"layers.{idx}.feed_forward.up_proj")
                    up_s = sf.get_tensor(f"layers.{idx}.feed_forward.up_proj_scale")
                    dn_w = sf.get_tensor(f"layers.{idx}.feed_forward.down_proj")
                    dn_s = sf.get_tensor(f"layers.{idx}.feed_forward.down_proj_scale")
                    enorm = sf.get_tensor(f"layers.{idx}.feed_forward.expert_output_norm.scale").float().to(device)
                    sh_up_ref = sf.get_tensor(f"layers.{idx}.feed_forward.shared_up_proj").T.contiguous().to(dtype=torch.bfloat16, device=device)
                    sh_dn_ref = sf.get_tensor(f"layers.{idx}.feed_forward.shared_down_proj").T.contiguous().to(dtype=torch.bfloat16, device=device)
                deq_u = {e: _dequant_mxfp4_expert(up_w[e].to(device), up_s[e].to(device)) for e in active_e}
                deq_d = {e: _dequant_mxfp4_expert(dn_w[e].to(device), dn_s[e].to(device)) for e in active_e}
                routed_f = torch.zeros((T, 8192), dtype=torch.float32, device=device)
                for t_i in range(T):
                    xt = ffn_in[t_i:t_i + 1]
                    for k_i in range(8):
                        e = int(topk[t_i, k_i].item())
                        w_k = float(rw[t_i, k_i].item())
                        h_e = F.relu(F.linear(xt, deq_u[e]).float()).square().to(torch.bfloat16)
                        y_e = F.linear(h_e, deq_d[e]).float()
                        y_n = rms(y_e, enorm[e]).to(torch.bfloat16)
                        routed_f[t_i] += y_n.squeeze(0).float() * w_k
                routed_bf16 = routed_f.to(torch.bfloat16)
                sh_h = F.relu(F.linear(ffn_in, sh_up_ref).float()).square().to(torch.bfloat16)
                sh_out = F.linear(sh_h, sh_dn_ref)
                sh_norm = rms(sh_out.float(), lw.shared_scale).to(torch.bfloat16).float()
                comb = (routed_bf16.float() + sh_norm).to(torch.bfloat16).float()
            comb_norm = rms(comb, lw.post_ffn_norm)
            residual = lw.post_ffn_bc * comb_norm + lw.post_ffn_rc * residual
            next_w = weights.layers[idx + 1].attention_norm if idx + 1 < 4 else weights.norm
            hidden = rms(residual, next_w).to(torch.bfloat16)

        head_ref = load_bf16("output.weight")
        ref_prefill_logits = F.linear(hidden[7:8], head_ref)
        ref_decode_logits = F.linear(hidden[8:9], head_ref)

        assert _calc_diff(prefill64_logits, ref_prefill_logits) < 0.008
        assert _calc_diff(prefill8_logits, ref_prefill_logits) < 0.008
        assert _calc_diff(decode_logits, ref_decode_logits) < 0.008
        assert int(prefill64_logits.argmax(-1).item()) == int(ref_prefill_logits.argmax(-1).item())
        assert int(prefill8_logits.argmax(-1).item()) == int(ref_prefill_logits.argmax(-1).item())
        assert int(decode_logits.argmax(-1).item()) == int(ref_decode_logits.argmax(-1).item())
        del router_plans
    finally:
        weights.close_host_regions()

    # Now verify full prepare() with compile_decoder=True + chunked 1024-token prefill MoE + incremental DSpark fc
    # + prompt_logprobs scored_prefill contract + split-scale clamp reporting.
    from google.protobuf.json_format import ParseDict
    from ignition.parameters import PromptLogprobsParameters
    from ignition.preparation import runtime_core_pb2 as contract_pb

    spec_kwargs = dict(
        draft_tokens=7,
        token_capacity=8,
        packed_verification=True,
        draft_prefix_selection="gpu",
        graph_budget=16,
    )
    if "max_draft_tokens" in getattr(_SpeculationCfg, "__dataclass_fields__", ()):
        spec_kwargs["max_draft_tokens"] = 7
    params = ErgoParameters(
        max_concurrency=1,
        prefill_chunk=1024,
        speculation=_SpeculationCfg(**spec_kwargs),
        prompt_logprobs=PromptLogprobsParameters(enabled=True),
        sm103_split_tier=True,
        sm103_hbm_experts=190,
        sm103_hbm_down_experts=8,
        sm103_host_lane_clusters=6,
        sm103_inline_csf=False,
        sm103_host_embed_tokens=True,
        sm103_nvfp4_shared=True,
        sm103_nvfp4_dspark_mlp=False,
        compiled_forwards=True,
        compile_workers=1,
        autotune_effort="off",
        draft_checkpoint=str(ERGO_DSPARK),
    )
    config = PreparationConfig(
        parameters=params,
        devices=(0,),
        context=4096,
        snapshot_budget_bytes=512 << 20,
        headroom_bytes=256 << 20,
        kernel_cache=cache,
        retain_graphs=True,
        draft_checkpoint=str(ERGO_DSPARK),
        max_layers=4,
    )
    prepared = prepare(ERGO_CHECKPOINT, config, core_storage=megamoe_core_storage)
    try:
        assert prepared.graphs
        assert not getattr(prepared, "persistent_workers", ())
        assert any(sig.kind == "prefill" for sig in prepared.signatures.values())
        assert any(sig.kind == "scored_prefill" for sig in prepared.signatures.values())
        assert any(sig.kind == "speculative" for sig in prepared.signatures.values())
        clamp_report = prepared.memory_report["split_scale_clamping"]
        assert clamp_report["policy"] == "bounded_outlier_clamp"
        assert clamp_report["max_allowed_delta"] == 1
        assert clamp_report["max_allowed_clamped_scales"] == 8
        assert clamp_report["observed_clamped_scales"] <= 8
        model_pb = ParseDict(prepared.server_config["model_contract"], contract_pb.ModelContract())
        scored_graphs = [g for g in model_pb.graphs if g.kind == contract_pb.SCORED_PREFILL]
        assert scored_graphs
        for sg in scored_graphs:
            target_inp = next(inp for inp in sg.inputs if inp.source == contract_pb.PROMPT_TARGET_TOKEN)
            assert target_inp.indexing == contract_pb.PACKED_TOKEN and target_inp.padding == -1
    finally:
        for res in prepared.resources:
            if hasattr(res, "close_host_regions"):
                res.close_host_regions()


@_CUDA_MARK
def test_ergo_rope_1m_context_parity_on_cuda():
    """Verify FP64-angle RoPE matches reference/ergo.py at 1M-token positions (target and DSpark)."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from hyperflare_recipes.components.ergo_qk_norm_rope import (
        dspark_qk_norm_neox_rope,
        ergo_qk_norm_rope,
        precompute_ergo_inv_freq,
    )
    from hyperflare_recipes.recipes.ergo.attention import rotary_inv_freq
    from hyperflare_recipes.reference.ergo import _apply_rotary_pos_emb, _rms_norm

    device = torch.device("cuda")
    torch.manual_seed(42)
    head_dim = 128
    num_q, num_kv = 4, 2
    eps = 1e-12
    theta = 1_000_000.0
    positions = torch.tensor([0, 127, 65_536, 524_288, 1_000_000, 1_048_575], dtype=torch.int64, device=device)
    t = positions.numel()

    qkv = torch.randn((t, (num_q + 2 * num_kv) * head_dim), dtype=torch.bfloat16, device=device)
    q_w = torch.randn((head_dim,), dtype=torch.float32, device=device)
    k_w = torch.randn((head_dim,), dtype=torch.float32, device=device)
    inv_freq = precompute_ergo_inv_freq(head_dim=head_dim, rope_theta=theta, device=device)
    ref_inv_freq = rotary_inv_freq(head_dim, theta, device)
    assert inv_freq.dtype == torch.float64
    assert torch.equal(inv_freq, ref_inv_freq)

    q_out, k_out, _ = ergo_qk_norm_rope(
        qkv,
        q_weight=q_w,
        k_weight=k_w,
        num_q_heads=num_q,
        num_kv_heads=num_kv,
        eps=eps,
        positions=positions,
        cos_sin_cache=inv_freq,
    )

    q_raw = qkv[:, : num_q * head_dim].view(t, num_q, head_dim)
    k_raw = qkv[:, num_q * head_dim : (num_q + num_kv) * head_dim].view(t, num_kv, head_dim)
    angles_f64 = positions.to(torch.float64)[:, None] * ref_inv_freq[None, :]
    emb = torch.repeat_interleave(angles_f64, 2, dim=-1)
    q_ref, k_ref = _apply_rotary_pos_emb(
        _rms_norm(q_raw, q_w, eps, out_dtype=torch.bfloat16),
        _rms_norm(k_raw, k_w, eps, out_dtype=torch.bfloat16),
        emb.cos().float(),
        emb.sin().float(),
    )
    assert (q_out.float() - q_ref.float()).abs().max().item() <= 2e-2
    assert (k_out.float() - k_ref.float()).abs().max().item() <= 2e-2

    # Verify DSpark half-split NeoX RoPE against FP64 reference at 1M positions.
    dq, dk, _ = dspark_qk_norm_neox_rope(
        qkv,
        q_weight=q_w,
        k_weight=k_w,
        inv_freq=inv_freq,
        positions=positions,
        num_q_heads=num_q,
        num_kv_heads=num_kv,
        eps=eps,
    )
    cos = torch.cos(angles_f64).float()[:, None, :]
    sin = torch.sin(angles_f64).float()[:, None, :]

    def _ref_neox(x, w):
        n = _rms_norm(x, w, eps, out_dtype=torch.bfloat16).float()
        l, r = n.chunk(2, dim=-1)
        return torch.cat((l * cos - r * sin, r * cos + l * sin), dim=-1).to(torch.bfloat16)

    assert (dq.float() - _ref_neox(q_raw, q_w).float()).abs().max().item() <= 2e-2
    assert (dk.float() - _ref_neox(k_raw, k_w).float()).abs().max().item() <= 2e-2


@_CUDA_MARK
def test_ergo_local_decode_pages_uses_reserved_extent_and_safe_tuning_pages(megamoe_core_storage):
    """Verify local_decode_pages covers reserved_backing and tuning_page_count stays within backed rows."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    _require_checkpoints()
    cfg = ModelConfig.load(ERGO_CHECKPOINT)
    shard = TensorParallelShard(0, 1)
    device = torch.device("cuda")
    pool = ContinuationPool.allocate(
        cfg,
        shard,
        slots=6,
        pages=4,
        device=device,
        storage=megamoe_core_storage,
        maximum_pages=8,
        maximum_rows=10,
        backed_slots=3,
        dspark=False,
    )
    assert pool.backing.shape[0] == 6
    assert pool.reserved_backing.shape[0] == 10
    assert int(pool.memory_capacity[0].item()) == 3

    key_pages, row_stride, win_pages = pool.local_decode_pages(1, "key")
    expected_reserved_pages = (pool.reserved_backing.shape[0] - 1) * row_stride + win_pages
    assert key_pages.shape[0] == expected_reserved_pages

    backed = int(pool.memory_capacity[0].item())
    safe_tuning_pages = (backed - 1) * row_stride + win_pages
    region = pool.layout.region("layer1.key")
    page_nbytes = 128 * cfg.attention(1).local(shard)[1] * cfg.attention(1).head_dim
    last_byte_end = region.offset + safe_tuning_pages * page_nbytes
    assert last_byte_end <= backed * pool.layout.row_bytes
    assert region.offset + (backed * row_stride) * page_nbytes > backed * pool.layout.row_bytes


@_CUDA_MARK
def test_ergo_sparse_down_decode_pdl_compiles_and_handles_empty_chunks(tmp_path):
    """Verify PDL decode kernel compiles cleanly and handles mixed empty/non-empty chunks without deadlocking."""
    device = _require_sm103()
    from hyperflare_recipes.components.ergo_split_down import (
        pack_down_neuron_major,
        pack_down_scales_4bit,
        prepare as prepare_split_down,
    )

    mod = prepare_split_down(_kernel_cache(tmp_path))
    torch.manual_seed(0)
    e = 2
    w_raw = torch.randint(0, 256, (e, 8192, 2048), dtype=torch.uint8, device=device)
    s_raw = torch.full((e, 8192, 128), 127, dtype=torch.uint8, device=device)
    w_hbm = pack_down_neuron_major(w_raw)
    w_host = torch.empty((0,), dtype=torch.uint8, device=device)
    s_base, s_delta = pack_down_scales_4bit(s_raw)
    down_slot_map = torch.tensor([0, 1], dtype=torch.int32, device=device)

    max_b = 4
    # Block 0 has 1 active neuron in tile 0; Block 1 has 0 active neurons (exercises num_k <= 0 skip path).
    sparse_act_idx = torch.zeros((max_b, 4096), dtype=torch.int16, device=device)
    sparse_act_idx[0, 0] = 3
    sparse_act_cnt = torch.zeros((max_b, 32), dtype=torch.int32, device=device)
    sparse_act_cnt[0, 0] = 1
    sparse_act_val = torch.zeros((max_b, 4096, 16), dtype=torch.bfloat16, device=device)
    sparse_act_val[0, 0, 0] = 1.0
    sparse_meta = torch.zeros((max_b, 258), dtype=torch.int32, device=device)
    sparse_meta[0, 0] = 0
    sparse_meta[0, 1] = 1
    sparse_meta[0, 2] = (0 << 8) | 0
    sparse_meta[1, 0] = 1
    sparse_meta[1, 1] = 1
    sparse_meta[1, 2] = (0 << 8) | 1
    sparse_num_blocks = torch.tensor([3], dtype=torch.int32, device=device)  # (2 + 1)

    sparse_tile_done = torch.zeros((max_b,), dtype=torch.int32, device=device)
    # Publish tile 0 for pb=0 (non-empty) and tile 0 for pb=1 (empty: num_k=0)
    sparse_ready_chunks = torch.zeros((max_b * 32,), dtype=torch.int32, device=device)
    sparse_ready_chunks[0] = ((0 << 8) | 0) + 1
    sparse_ready_chunks[1] = ((1 << 8) | 0) + 1
    sparse_ready_chunk_tail = torch.tensor([2], dtype=torch.int32, device=device)
    sparse_published_blocks = torch.tensor([2], dtype=torch.int32, device=device)
    sparse_task_cursor = torch.zeros((1,), dtype=torch.int32, device=device)

    post_norm = torch.ones((e, 8192), dtype=torch.bfloat16, device=device)
    topk_idx = torch.tensor([[0, 1, 0, 0, 0, 0, 0, 0]], dtype=torch.int64, device=device)
    topk_weights = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=device)
    v_buf = torch.zeros((max_b, 16, 8192), dtype=torch.int64, device=device)
    slot_out = torch.zeros((1, 8, 8192), dtype=torch.bfloat16, device=device)
    y_pdl = torch.zeros((1, 8192), dtype=torch.bfloat16, device=device)
    y_std = torch.zeros((1, 8192), dtype=torch.bfloat16, device=device)

    # Verify C++ shape/dtype guards reject invalid post_norm, slot_out, legacy 1D sparse_act_cnt, and float32 v_buf.
    with pytest.raises(RuntimeError, match="post_norm_w must have shape"):
        mod.run_sparse_down_decode_pdl(
            w_hbm, w_host, down_slot_map, s_base, s_delta,
            sparse_act_idx, sparse_act_cnt, sparse_act_val, sparse_meta, sparse_num_blocks,
            sparse_tile_done, sparse_ready_chunks, sparse_ready_chunk_tail, sparse_published_blocks,
            sparse_task_cursor, post_norm[0], topk_idx, topk_weights, v_buf, slot_out, None, y_pdl, 64, 1e-12,
        )
    with pytest.raises(RuntimeError, match="slot_out must have dtype"):
        mod.run_sparse_down_decode(
            w_hbm, w_host, down_slot_map, s_base, s_delta,
            sparse_act_idx, sparse_act_cnt, sparse_act_val, sparse_meta, sparse_num_blocks,
            post_norm, topk_idx, topk_weights, v_buf, slot_out.float(), None, y_std, 1, 1e-12,
        )
    with pytest.raises(RuntimeError, match="sparse_act_cnt must have shape \\[max_blocks, 32\\]"):
        mod.run_sparse_down_decode(
            w_hbm, w_host, down_slot_map, s_base, s_delta,
            sparse_act_idx, torch.zeros((max_b,), dtype=torch.int32, device=device), sparse_act_val,
            sparse_meta, sparse_num_blocks, post_norm, topk_idx, topk_weights, v_buf, slot_out, None, y_std, 1, 1e-12,
        )
    with pytest.raises(RuntimeError, match="v_buf must have dtype"):
        mod.run_sparse_down_decode(
            w_hbm, w_host, down_slot_map, s_base, s_delta,
            sparse_act_idx, sparse_act_cnt, sparse_act_val, sparse_meta, sparse_num_blocks,
            post_norm, topk_idx, topk_weights, v_buf.float(), slot_out, None, y_std, 1, 1e-12,
        )

    mod.run_sparse_down_decode_pdl(
        w_hbm, w_host, down_slot_map, s_base, s_delta,
        sparse_act_idx, sparse_act_cnt, sparse_act_val, sparse_meta, sparse_num_blocks,
        sparse_tile_done, sparse_ready_chunks, sparse_ready_chunk_tail, sparse_published_blocks,
        sparse_task_cursor, post_norm, topk_idx, topk_weights, v_buf, slot_out, None, y_pdl, 64, 1e-12,
    )
    torch.cuda.synchronize()
    assert int(sparse_act_cnt.sum().item()) == 0
    # Reset buffers for standalone comparison (run_sparse_down_decode_pdl resets sparse_act_cnt/sparse_num_blocks).
    sparse_act_cnt[0, 0] = 1
    sparse_num_blocks[0] = 3
    mod.run_sparse_down_decode(
        w_hbm, w_host, down_slot_map, s_base, s_delta,
        sparse_act_idx, sparse_act_cnt, sparse_act_val, sparse_meta, sparse_num_blocks,
        post_norm, topk_idx, topk_weights, v_buf, slot_out, None, y_std, 1, 1e-12,
    )
    torch.cuda.synchronize()
    assert torch.equal(y_pdl, y_std)


@_CUDA_MARK
def test_pack_down_scales_4bit_enforces_clamp_bounds(tmp_path):
    """Verify pack_down_scales_4bit defaults to lossless and enforces explicit bounded outlier clamping."""
    device = _require_sm103()
    from hyperflare_recipes.components.ergo_split_down import (
        ScalePackStats,
        pack_down_scales_4bit,
        prepare as prepare_split_down,
    )

    prepare_split_down(_kernel_cache(tmp_path), device=device)
    scales = torch.full((1, 8192, 128), 124, dtype=torch.uint8, device=device)
    scales[0, 0, 0] = 109  # span = 15 -> lossless
    _, _, lossless_stats = pack_down_scales_4bit(scales, return_stats=True)
    assert lossless_stats == ScalePackStats(observed_max_delta=0, clamped_count=0, total_scales=8192 * 128)

    # 3 scales clamped by +1 exponent (matching Amazon-FMR/Ergo layer 61 expert 174):
    # default lossless policy rejects them; explicit bounded-loss policy accepts and reports exact stats.
    scales_one = scales.clone()
    scales_one[0, 0:3, 0] = 108  # span = 16 -> delta = 1
    with pytest.raises(ValueError, match="exponent clamping exceeded bound"):
        pack_down_scales_4bit(scales_one)
    _, _, clamped_stats = pack_down_scales_4bit(
        scales_one, max_clamp_delta=1, max_clamped_count=8, return_stats=True
    )
    assert clamped_stats == ScalePackStats(observed_max_delta=1, clamped_count=3, total_scales=8192 * 128)

    # Exponent delta = 2 exceeds max_clamp_delta=1.
    scales_two = scales.clone()
    scales_two[0, 0, 0] = 107  # span = 17 -> delta = 2
    with pytest.raises(ValueError, match="exponent clamping exceeded bound"):
        pack_down_scales_4bit(scales_two, max_clamp_delta=1, max_clamped_count=8)

    # Widespread +1 clamping exceeds max_clamped_count=8.
    scales_many = scales.clone()
    scales_many[0, 0:32, 0] = 108
    with pytest.raises(ValueError, match="exponent clamping exceeded bound"):
        pack_down_scales_4bit(scales_many, max_clamp_delta=1, max_clamped_count=8)

    # Deferred layer-level accumulator combines multiple batches before one host read.
    from hyperflare_recipes.components.ergo_split_down import validate_scale_pack_stats

    shared_stats = torch.zeros((2,), dtype=torch.int32, device=device)
    pack_down_scales_4bit(scales, clamp_stats=shared_stats)
    pack_down_scales_4bit(scales_one, clamp_stats=shared_stats)
    combined = validate_scale_pack_stats(
        shared_stats, total_scales=2 * 8192 * 128, max_clamp_delta=1, max_clamped_count=8
    )
    assert combined == ScalePackStats(observed_max_delta=1, clamped_count=3, total_scales=2 * 8192 * 128)
    with pytest.raises(ValueError, match="exponent clamping exceeded bound"):
        validate_scale_pack_stats(
            shared_stats, total_scales=2 * 8192 * 128, max_clamp_delta=1, max_clamped_count=2
        )


def test_ergo_scored_prefill_contract_speculation_policy_and_native_dense_option():
    """Verify scored_prefill contract, draft_prefix_selection validation, and native_dense_activations wiring."""
    from dataclasses import replace
    from types import SimpleNamespace
    from google.protobuf.json_format import ParseDict
    from ignition.preparation.execution import GraphSignature
    from ignition.preparation import runtime_core_pb2 as p
    from ignition.parameters import PromptLogprobsParameters, SpeculationParameters

    from hyperflare_recipes.components.prompt_logprobs import prefill_modes
    from hyperflare_recipes.parameters import NativeDenseActivationsParameters
    from hyperflare_recipes.recipes.ergo_parallax.contract import prepare as prepare_contract
    from hyperflare_recipes.recipes.ergo_parallax.recipe import _DEFAULT_PARAMETERS

    # 1. Verify PreparationConfig honors draft_prefix_selection and rejects unsupported combinations.
    gpu_cfg = PreparationConfig(draft_checkpoint="/tmp/fake-dspark")
    assert gpu_cfg.packed_verification is True
    assert gpu_cfg.draft_prefix_selection == "gpu"

    cpu_params = replace(
        _DEFAULT_PARAMETERS,
        speculation=SpeculationParameters(
            draft_tokens=7,
            max_draft_tokens=7,
            token_capacity=64,
            packed_verification=False,
            draft_prefix_selection="cpu",
            graph_budget=64,
        ),
    )
    cpu_cfg = PreparationConfig(parameters=cpu_params, draft_checkpoint="/tmp/fake-dspark")
    assert cpu_cfg.packed_verification is False
    assert cpu_cfg.draft_prefix_selection == "cpu"

    with pytest.raises(ValueError, match="packed verification requires draft_prefix_selection='gpu'"):
        PreparationConfig(
            draft_checkpoint="/tmp/fake-dspark",
            packed_verification=True,
            draft_prefix_selection="cpu",
        )
    with pytest.raises(ValueError, match="GPU draft prefix selection requires packed_verification=True"):
        PreparationConfig(
            draft_checkpoint="/tmp/fake-dspark",
            packed_verification=False,
            draft_prefix_selection="gpu",
        )

    # 2. Verify native_dense_activations option and explicit split-scale clamp parameters are exposed.
    native_params = replace(
        _DEFAULT_PARAMETERS,
        native_dense_activations=NativeDenseActivationsParameters(enabled=True),
        sm103_split_scale_max_clamp_delta=0,
        sm103_split_scale_max_clamped_scales=0,
    )
    native_cfg = PreparationConfig(parameters=native_params)
    assert native_cfg.native_dense_activations is True
    assert native_cfg.parameters.sm103_split_scale_max_clamp_delta == 0
    assert native_cfg.parameters.sm103_split_scale_max_clamped_scales == 0

    # 3. Verify Ergo contract serialization for scored_prefill and GPU vs CPU speculation selectors.
    base_inputs = ("token_ids", "positions", "query_lengths", "query_start_loc", "slot_mapping", "sampling_grammar_mask")
    packed_gpu_inputs = tuple(f for f in base_inputs if f != "query_lengths") + ("speculative_prefix_limits",)
    fake_pool = SimpleNamespace(
        layout=SimpleNamespace(
            row_bytes=64,
            region=lambda name: SimpleNamespace(offset=0, nbytes=8),
        )
    )

    signatures = {}
    for kind, mode, capacities in prefill_modes((128,), (1,), scoring=True):
        for cap in capacities:
            fields = (*base_inputs, "prompt_target_tokens") if kind == "scored_prefill" else base_inputs
            signatures[f"{kind}{cap}"] = GraphSignature(
                kind,
                1 if mode == "prefill" else cap,
                cap if mode == "prefill" else 1,
                fields,
                speculation_enabled=(mode == "prefill"),
            )
    signatures["packed-speculative1x8-drafts7-tokens8"] = GraphSignature(
        "speculative", 1, 8, packed_gpu_inputs, speculation_enabled=True, packed_token_capacity=8, draft_tokens=7, confidence_width=7
    )
    signatures["cpu-speculative1x8-tokens8"] = GraphSignature(
        "speculative", 1, 8, base_inputs, speculation_enabled=True, packed_token_capacity=8
    )

    contract_dict = prepare_contract(signatures, {}, fake_pool, vocabulary=128, draft_lag=0)
    contract_pb = ParseDict(contract_dict, p.ModelContract())
    by_name = {g.graph: g for g in contract_pb.graphs}

    scored_graph = by_name["scored_prefill128"]
    assert scored_graph.kind == p.SCORED_PREFILL
    target_input = next(inp for inp in scored_graph.inputs if inp.source == p.PROMPT_TARGET_TOKEN)
    assert target_input.indexing == p.PACKED_TOKEN and target_input.padding == -1
    assert all(inp.source != p.PROMPT_TARGET_TOKEN for inp in by_name["prefill128"].inputs)

    gpu_sig = signatures["packed-speculative1x8-drafts7-tokens8"]
    assert "speculative_prefix_limits" in gpu_sig.inputs
    assert "query_lengths" not in gpu_sig.inputs
    assert gpu_sig.confidence_width == 7
    assert by_name["packed-speculative1x8-drafts7-tokens8"].kind == p.SPECULATIVE

    cpu_sig = signatures["cpu-speculative1x8-tokens8"]
    assert "query_lengths" in cpu_sig.inputs
    assert "speculative_prefix_limits" not in cpu_sig.inputs
    assert cpu_sig.confidence_width == 0
    assert by_name["cpu-speculative1x8-tokens8"].kind == p.SPECULATIVE


def test_ergo_moe_oversized_prefill_chunk_and_tail_dispatch(monkeypatch):
    """Verify oversized prefill (4160 rows) uses one 4096-row chunk plus one 64-row tail (2 calls, not 65)."""
    from types import SimpleNamespace
    from hyperflare_recipes.recipes.ergo_parallax import ffn as ffn_mod

    dispatched_rows = []

    class _StubGate:
        def __init__(self, source, weight, out, *, session, name):
            self.expected_rows = source.shape[0]
            self.weight = weight

        def functional(self, *, session):
            return self

        def __call__(self, x):
            assert x.shape[0] == self.expected_rows
            return (x.float() @ self.weight.float().T)

    class _StubMegaMoe:
        def __init__(self, source, ids_ex, probs_ex, pad_ex, *args, **kwargs):
            self.expected_rows = source.shape[0]
            self.split_down = kwargs.get("split_down")

        def __call__(self, h, ids, probs, pad):
            assert h.shape[0] == self.expected_rows
            dispatched_rows.append(h.shape[0])
            scale = (probs * (ids.float() + 1.0)).sum(dim=-1, keepdim=True)
            return (h.float() * scale).to(h.dtype)

    class _StubShared:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, *, session):
            return self

        def __call__(self, x):
            return x * 0.5

    monkeypatch.setattr(ffn_mod, "UnquantizedProjection", _StubGate)
    monkeypatch.setattr(ffn_mod, "PreparedMegaMoe", _StubMegaMoe)
    monkeypatch.setattr(ffn_mod, "PreparedUngatedMLP", _StubShared)

    torch.manual_seed(7)
    rows, hidden, num_experts, top_k = 4160, 16, 8, 2
    gate_w = torch.randn((num_experts, hidden), dtype=torch.bfloat16)
    router_bias = torch.randn((num_experts,), dtype=torch.float32) * 0.1
    expert_map = torch.arange(num_experts, dtype=torch.int32)
    weights = SimpleNamespace(
        gate_weight=gate_w,
        router_bias=router_bias,
        post_expert_norm=None,
        shared_up=None,
        shared_down=None,
        experts=SimpleNamespace(
            routed=None,
            shared=None,
            workspace=None,
            host_tier=None,
            csf_scales=None,
            csf_handle=None,
            expert_map=expert_map,
            split_down=object(),
        ),
    )
    cfg = SimpleNamespace(top_k=top_k, routed_scaling_factor=1.5, rms_norm_eps=1e-6)
    source = torch.randn((rows, hidden), dtype=torch.bfloat16)
    scratch = SimpleNamespace(
        shared_projected=None,
        shared_intermediate=None,
        shared_output=None,
        router_logits=torch.zeros((rows, num_experts), dtype=torch.float32),
    )
    moe = ffn_mod.PreparedErgoMoE(weights, cfg, source, scratch, session=None, name="layer1.ffn")
    assert moe.moe_chunk == ffn_mod.MOE_MAX_CHUNK_TOKENS == 4096
    assert moe.moe_tail == 64

    padding = torch.zeros((rows,), dtype=torch.bool)
    routed_out, shared_out = moe(source, padding)
    assert dispatched_rows == [4096, 64]

    # Exact reference computed in one shot across all 4160 rows.
    logits_ref = source.float() @ gate_w.float().T
    u_ref = torch.sigmoid(logits_ref)
    topk_ref = torch.topk(u_ref + router_bias, top_k, dim=-1).indices
    w_ref = torch.gather(u_ref, 1, topk_ref)
    probs_ref = w_ref / (w_ref.sum(dim=-1, keepdim=True) + 1e-20) * cfg.routed_scaling_factor
    ids_ref = expert_map[topk_ref].to(torch.int32)
    expected_routed = (source.float() * (probs_ref * (ids_ref.float() + 1.0)).sum(dim=-1, keepdim=True)).to(source.dtype)
    assert torch.equal(routed_out, expected_routed)
    assert torch.equal(shared_out, source * 0.5)


@_CUDA_MARK
def test_ergo_sparse_down_decode_two_row_rmsnorm_bounds_and_ue8m0_endpoints(tmp_path):
    """Verify multi-row decode RMSNorm parity against reference, scatter bounds, and UE8M0 0/255 endpoints."""
    device = _require_sm103()
    from hyperflare_recipes.components.ergo_split_down import (
        pack_down_neuron_major,
        pack_down_scales_4bit,
        prepare as prepare_split_down,
    )
    from hyperflare_recipes.reference.ergo import dequantize_mxfp4

    mod = prepare_split_down(_kernel_cache(tmp_path), device=device)
    assert mod.prepare_persistent_prefill(device.index) == torch.cuda.get_device_properties(device).multi_processor_count

    # 1. Two rows with very different norms in the SAME expert block (valid_m=2) across BOTH decode paths,
    #    checked against an independent PyTorch FP32 reference (catches smem_sq[0] race across warps).
    torch.manual_seed(42)
    e = 2
    w_raw = torch.randint(0, 256, (e, 8192, 2048), dtype=torch.uint8, device=device)
    s_raw = torch.randint(120, 132, (e, 8192, 128), dtype=torch.uint8, device=device)
    w_hbm = pack_down_neuron_major(w_raw)
    w_host = torch.empty((0,), dtype=torch.uint8, device=device)
    s_base, s_delta = pack_down_scales_4bit(s_raw)
    down_slot_map = torch.tensor([0, 1], dtype=torch.int32, device=device)

    max_b = 4
    active_neurons = [0, 31, 32, 63, 127, 255, 512, 1024]
    sparse_act_idx = torch.zeros((max_b, 4096), dtype=torch.int16, device=device)
    sparse_act_val = torch.zeros((max_b, 4096, 16), dtype=torch.bfloat16, device=device)
    tile_counts = [0] * 32
    active_slots: list[tuple[int, int]] = []
    # Row 0 has small norm (~0.125), Row 1 has large norm (~32.0), Row 2 has medium norm (~2.5).
    # Place each active neuron inside its canonical 128-neuron tile slice (tile * 128 + local_idx).
    for idx_i, neuron in enumerate(active_neurons):
        tile = neuron // 128
        slot = tile * 128 + tile_counts[tile]
        tile_counts[tile] += 1
        active_slots.append((slot, neuron))
        sparse_act_idx[0, slot] = neuron
        sparse_act_val[0, slot, 0] = 0.125 * (1.0 if idx_i % 2 == 0 else -0.5)
        sparse_act_val[0, slot, 1] = 32.0 * (1.0 if idx_i % 3 != 0 else -0.75)
        sparse_act_val[0, slot, 2] = 2.5 * (1.0 if idx_i % 2 == 1 else -1.0)
    nonempty_tiles = [t for t, c in enumerate(tile_counts) if c > 0]

    sparse_meta = torch.zeros((max_b, 258), dtype=torch.int32, device=device)
    sparse_meta[0, 0] = 0
    sparse_meta[0, 1] = 3
    sparse_meta[0, 2] = (0 << 8) | 0
    sparse_meta[0, 3] = (1 << 8) | 0
    sparse_meta[0, 4] = (2 << 8) | 0

    post_norm = (0.75 + 0.5 * torch.rand((e, 8192), dtype=torch.float32, device=device)).to(torch.bfloat16)
    topk_idx = torch.zeros((3, 8), dtype=torch.int64, device=device)
    topk_weights = torch.zeros((3, 8), dtype=torch.float32, device=device)
    topk_weights[:, 0] = torch.tensor([0.8, 0.5, 1.2], dtype=torch.float32, device=device)

    # Independent PyTorch reference using reference.ergo.dequantize_mxfp4.
    w_ref = dequantize_mxfp4(w_raw[0], s_raw[0])  # [8192, 4096] FP32
    y_ref = torch.zeros((3, 8192), dtype=torch.bfloat16, device=device)
    for row_i in range(3):
        acc = torch.zeros((8192,), dtype=torch.float32, device=device)
        for slot, neuron in active_slots:
            acc = acc + sparse_act_val[0, slot, row_i].float() * w_ref[:, neuron]
        v_bf16 = acc.to(torch.bfloat16).float()
        inv_rms = torch.rsqrt(v_bf16.square().mean() + 1e-12)
        normed = (v_bf16 * inv_rms * post_norm[0].float()).to(torch.bfloat16).float()
        y_ref[row_i] = (normed * topk_weights[row_i, 0]).to(torch.bfloat16)

    outputs_by_mode: dict[str, torch.Tensor] = {}
    for label, use_pdl, split_k, tile_order in (
        ("sk1", False, 1, None),
        ("sk4", False, 4, None),
        ("sk32", False, 32, None),
        ("pdl_fwd", True, 0, nonempty_tiles),
        ("pdl_rev", True, 0, list(reversed(nonempty_tiles))),
    ):
        sparse_act_cnt = torch.zeros((max_b, 32), dtype=torch.int32, device=device)
        sparse_act_cnt[0] = torch.tensor(tile_counts, dtype=torch.int32, device=device)
        sparse_num_blocks = torch.tensor([2], dtype=torch.int32, device=device)
        v_buf = torch.zeros((max_b, 16, 8192), dtype=torch.int64, device=device)
        slot_out = torch.zeros((3, 8, 8192), dtype=torch.bfloat16, device=device)
        y_out = torch.zeros((3, 8192), dtype=torch.bfloat16, device=device)
        if use_pdl:
            assert tile_order is not None
            sparse_tile_done = torch.zeros((max_b,), dtype=torch.int32, device=device)
            sparse_ready_chunks = torch.zeros((max_b * 32,), dtype=torch.int32, device=device)
            for pos, tile in enumerate(tile_order):
                sparse_ready_chunks[pos] = ((0 << 8) | tile) + 1
            sparse_ready_chunk_tail = torch.tensor([len(tile_order)], dtype=torch.int32, device=device)
            sparse_published_blocks = torch.tensor([1], dtype=torch.int32, device=device)
            sparse_task_cursor = torch.zeros((1,), dtype=torch.int32, device=device)
            mod.run_sparse_down_decode_pdl(
                w_hbm, w_host, down_slot_map, s_base, s_delta,
                sparse_act_idx, sparse_act_cnt, sparse_act_val, sparse_meta, sparse_num_blocks,
                sparse_tile_done, sparse_ready_chunks, sparse_ready_chunk_tail, sparse_published_blocks,
                sparse_task_cursor, post_norm, topk_idx, topk_weights, v_buf, slot_out, None, y_out, 64, 1e-12,
            )
        else:
            mod.run_sparse_down_decode(
                w_hbm, w_host, down_slot_map, s_base, s_delta,
                sparse_act_idx, sparse_act_cnt, sparse_act_val, sparse_meta, sparse_num_blocks,
                post_norm, topk_idx, topk_weights, v_buf, slot_out, None, y_out, split_k, 1e-12,
            )
        torch.cuda.synchronize()
        assert int(sparse_act_cnt.sum().item()) == 0, f"sparse_act_cnt not reset ({label})"
        for row_i in range(3):
            assert _calc_diff(y_out[row_i], y_ref[row_i]) < 1e-4, f"row {row_i} mismatch ({label})"
        outputs_by_mode[label] = y_out
    for label, y_out in outputs_by_mode.items():
        assert torch.equal(y_out, outputs_by_mode["sk1"]), f"{label} diverged from sk1"

    # 2. Defensive scatter bound: valid_m = 17 in block 0 must not overwrite sentinel in block 1 row 0.
    v_buf_guard = torch.zeros((2, 16, 8192), dtype=torch.int64, device=device)
    v_buf_guard[1, 0, :] = 123
    guard_cnt = torch.zeros((2, 32), dtype=torch.int32, device=device)
    guard_cnt[0, 0] = 1
    bad_meta = torch.zeros((2, 258), dtype=torch.int32, device=device)
    bad_meta[0, 0] = 0
    bad_meta[0, 1] = 17
    for m in range(17):
        bad_meta[0, 2 + m] = (0 << 8) | 0
    mod.run_sparse_down_decode(
        w_hbm, w_host, down_slot_map, s_base, s_delta,
        sparse_act_idx[:2], guard_cnt,
        sparse_act_val[:2], bad_meta, torch.tensor([2], dtype=torch.int32, device=device),
        post_norm, topk_idx[:1], topk_weights[:1], v_buf_guard,
        torch.zeros((1, 8, 8192), dtype=torch.bfloat16, device=device),
        None, torch.zeros((1, 8192), dtype=torch.bfloat16, device=device), 1, 1e-12,
    )
    torch.cuda.synchronize()
    assert torch.all(v_buf_guard[1, 0, :] == 123)

    # 3. UE8M0 endpoint codes (0 -> 2^-127 and 255 -> NaN) with nonzero FP4 nibble 7 (6.0).
    w_six = torch.full((1, 8192, 2048), 0x77, dtype=torch.uint8, device=device)
    w_six_hbm = pack_down_neuron_major(w_six)
    one_slot = torch.tensor([0], dtype=torch.int32, device=device)
    ones_norm = torch.ones((1, 8192), dtype=torch.bfloat16, device=device)
    one_idx = torch.zeros((1, 8), dtype=torch.int64, device=device)
    one_w = torch.zeros((1, 8), dtype=torch.float32, device=device)
    one_w[0, 0] = 1.0

    # Endpoint 0: 2^-127 * 6.0 * 2^120 = 6.0 * 2^-7 = 0.046875 -> RMSNorm(const) = 1.0 (not 0.0!).
    s_zero = torch.zeros((1, 8192, 128), dtype=torch.uint8, device=device)
    sb0, sd0 = pack_down_scales_4bit(s_zero)
    act_idx_ep = torch.zeros((1, 4096), dtype=torch.int16, device=device)
    act_val_ep = torch.zeros((1, 4096, 16), dtype=torch.bfloat16, device=device)
    act_val_ep[0, 0, 0] = torch.tensor(float(2**120), dtype=torch.bfloat16, device=device)
    meta_ep = torch.zeros((1, 258), dtype=torch.int32, device=device)
    meta_ep[0, 0] = 0
    meta_ep[0, 1] = 1
    meta_ep[0, 2] = 0
    y_ep0 = torch.zeros((1, 8192), dtype=torch.bfloat16, device=device)
    ep_cnt = torch.zeros((1, 32), dtype=torch.int32, device=device)
    ep_cnt[0, 0] = 1
    mod.run_sparse_down_decode(
        w_six_hbm, w_host, one_slot, sb0, sd0,
        act_idx_ep, ep_cnt, act_val_ep, meta_ep,
        torch.tensor([2], dtype=torch.int32, device=device),
        ones_norm, one_idx, one_w,
        torch.zeros((1, 16, 8192), dtype=torch.int64, device=device),
        torch.zeros((1, 8, 8192), dtype=torch.bfloat16, device=device),
        None, y_ep0, 1, 1e-12,
    )
    torch.cuda.synchronize()
    assert torch.allclose(y_ep0.float(), torch.ones_like(y_ep0.float()), atol=2e-2)

    # Endpoint 255: UE8M0 NaN * 6.0 * 1.0 -> NaN (not +Inf and not 0.0).
    s_nan = torch.full((1, 8192, 128), 255, dtype=torch.uint8, device=device)
    sb255, sd255 = pack_down_scales_4bit(s_nan)
    act_val_ep[0, 0, 0] = 1.0
    ep_cnt[0, 0] = 1
    y_ep255 = torch.zeros((1, 8192), dtype=torch.bfloat16, device=device)
    mod.run_sparse_down_decode(
        w_six_hbm, w_host, one_slot, sb255, sd255,
        act_idx_ep, ep_cnt, act_val_ep, meta_ep,
        torch.tensor([2], dtype=torch.int32, device=device),
        ones_norm, one_idx, one_w,
        torch.zeros((1, 16, 8192), dtype=torch.int64, device=device),
        torch.zeros((1, 8, 8192), dtype=torch.bfloat16, device=device),
        None, y_ep255, 1, 1e-12,
    )
    torch.cuda.synchronize()
    assert torch.isnan(y_ep255).all()

    # 4. Persistent prefill down_proj (block_m=128 with v_buf) exercises per-device 208 KiB smem opt-in
    #    and UE8M0 endpoint decoding on the Tensor Core path as well.
    dense_act = torch.zeros((128, 4096), dtype=torch.bfloat16, device=device)
    dense_act[0, 0] = torch.tensor(float(2**120), dtype=torch.bfloat16, device=device)
    persist_vbuf = torch.zeros((256 * 512,), dtype=torch.float32, device=device)
    y_prefill_ep0 = torch.zeros((1, 8192), dtype=torch.bfloat16, device=device)
    mod.run_prefill_down(
        w_six_hbm, w_host, one_slot, sb0, sd0,
        dense_act, meta_ep, torch.tensor([2], dtype=torch.int32, device=device),
        ones_norm, one_idx, one_w,
        torch.zeros((1, 8, 8192), dtype=torch.bfloat16, device=device),
        torch.zeros((1, 8), dtype=torch.float32, device=device),
        None, y_prefill_ep0, 128, 1e-12, persist_vbuf,
    )
    torch.cuda.synchronize()
    assert torch.allclose(y_prefill_ep0.float(), torch.ones_like(y_prefill_ep0.float()), atol=2e-2)

    dense_act[0, 0] = 1.0
    y_prefill_ep255 = torch.zeros((1, 8192), dtype=torch.bfloat16, device=device)
    mod.run_prefill_down(
        w_six_hbm, w_host, one_slot, sb255, sd255,
        dense_act, meta_ep, torch.tensor([2], dtype=torch.int32, device=device),
        ones_norm, one_idx, one_w,
        torch.zeros((1, 8, 8192), dtype=torch.bfloat16, device=device),
        torch.zeros((1, 8), dtype=torch.float32, device=device),
        None, y_prefill_ep255, 128, 1e-12, persist_vbuf,
    )
    torch.cuda.synchronize()
    assert torch.isnan(y_prefill_ep255).all()

    # 5. Multi-slot decode weighted reduction matches reference/prefill BF16 rounding (unweighted
    #    BF16 RMSNorm per slot, then FP32 weighted sum across slots before one final BF16 cast).
    w_two_hbm = pack_down_neuron_major(torch.full((2, 8192, 2048), 0x77, dtype=torch.uint8, device=device))
    two_slots = torch.tensor([0, 1], dtype=torch.int32, device=device)
    s_unit = torch.full((2, 8192, 128), 127, dtype=torch.uint8, device=device)
    sb_u, sd_u = pack_down_scales_4bit(s_unit)
    w_norm_var = torch.stack(
        [
            torch.linspace(0.75, 1.25, 8192, dtype=torch.bfloat16, device=device),
            torch.linspace(1.25, 0.75, 8192, dtype=torch.bfloat16, device=device),
        ],
        dim=0,
    )
    act_idx_ms = torch.zeros((2, 4096), dtype=torch.int16, device=device)
    act_val_ms = torch.zeros((2, 4096, 16), dtype=torch.bfloat16, device=device)
    act_val_ms[0, 0, 0] = 1.0
    act_val_ms[1, 0, 0] = 1.0
    meta_ms = torch.zeros((2, 258), dtype=torch.int32, device=device)
    meta_ms[0, 0] = 0
    meta_ms[0, 1] = 1
    meta_ms[0, 2] = (0 << 8) | 0
    meta_ms[1, 0] = 1
    meta_ms[1, 1] = 1
    meta_ms[1, 2] = (0 << 8) | 1
    ms_idx = torch.full((1, 8), -1, dtype=torch.int64, device=device)
    ms_idx[0, 0] = 0
    ms_idx[0, 1] = 1
    ms_w = torch.zeros((1, 8), dtype=torch.float32, device=device)
    ms_w[0, 0] = 0.3712345
    ms_w[0, 1] = 0.6287655
    slot_ms = torch.zeros((1, 8, 8192), dtype=torch.bfloat16, device=device)
    y_ms = torch.zeros((1, 8192), dtype=torch.bfloat16, device=device)
    ms_cnt = torch.zeros((2, 32), dtype=torch.int32, device=device)
    ms_cnt[0, 0] = 1
    ms_cnt[1, 0] = 1
    mod.run_sparse_down_decode(
        w_two_hbm, w_host, two_slots, sb_u, sd_u,
        act_idx_ms, ms_cnt, act_val_ms, meta_ms,
        torch.tensor([3], dtype=torch.int32, device=device),
        w_norm_var, ms_idx, ms_w,
        torch.zeros((2, 16, 8192), dtype=torch.int64, device=device),
        slot_ms, None, y_ms, 1, 1e-12,
    )
    torch.cuda.synchronize()
    expected_norm0 = w_norm_var[0].float().to(torch.bfloat16)
    expected_norm1 = w_norm_var[1].float().to(torch.bfloat16)
    expected_y = (expected_norm0.float() * ms_w[0, 0] + expected_norm1.float() * ms_w[0, 1]).to(torch.bfloat16)
    assert torch.equal(slot_ms[0, 0], expected_norm0)
    assert torch.equal(slot_ms[0, 1], expected_norm1)
    assert torch.equal(y_ms[0], expected_y)


def test_ergo_sm103_config_loader_honors_clamp_overrides_and_alpha_guard(tmp_path, monkeypatch):
    """Verify --sm103-config honors CLI clamp/context overrides and FlashInfer alpha priming guards."""
    from dataclasses import replace
    from types import SimpleNamespace

    from hyperflare_recipes.recipes.ergo_parallax.bootstrap import _prime_flashinfer_cute_dsl_alpha_one
    from hyperflare_recipes.recipes.ergo_parallax.recipe import _DEFAULT_PARAMETERS, _load_sm103_config

    bundled = (
        Path(__file__).resolve().parents[2]
        / "hyperflare_recipes"
        / "recipes"
        / "ergo_parallax"
        / "assets"
        / "sm103_split_tier_gb300.json"
    )
    loaded = _load_sm103_config(bundled, _DEFAULT_PARAMETERS, context=131072)
    assert loaded.split_scale_max_clamp_delta == 1
    assert loaded.split_scale_max_clamped_scales == 8
    assert loaded.context == 131072

    lossless_params = replace(
        _DEFAULT_PARAMETERS,
        sm103_split_scale_max_clamp_delta=0,
        sm103_split_scale_max_clamped_scales=0,
    )
    loaded_lossless = _load_sm103_config(bundled, lossless_params, context=65536)
    assert loaded_lossless.split_scale_max_clamp_delta == 0
    assert loaded_lossless.split_scale_max_clamped_scales == 0

    wider_params = replace(
        _DEFAULT_PARAMETERS,
        sm103_split_scale_max_clamp_delta=2,
        sm103_split_scale_max_clamped_scales=16,
    )
    loaded_wider = _load_sm103_config(bundled, wider_params, context=65536)
    assert loaded_wider.split_scale_max_clamp_delta == 2
    assert loaded_wider.split_scale_max_clamped_scales == 16

    # Legacy split-tier JSON omitting clamp keys must inherit CLI defaults/flags rather than crashing at (0, 0).
    raw = json.loads(bundled.read_text())
    raw.pop("split_scale_max_clamp_delta", None)
    raw.pop("split_scale_max_clamped_scales", None)
    legacy_path = tmp_path / "legacy_split.json"
    legacy_path.write_text(json.dumps(raw))
    loaded_legacy = _load_sm103_config(legacy_path, _DEFAULT_PARAMETERS, context=65536)
    assert loaded_legacy.split_scale_max_clamp_delta == 1
    assert loaded_legacy.split_scale_max_clamped_scales == 8
    loaded_legacy_lossless = _load_sm103_config(legacy_path, lossless_params, context=65536)
    assert loaded_legacy_lossless.split_scale_max_clamp_delta == 0
    assert loaded_legacy_lossless.split_scale_max_clamped_scales == 0

    # Explicit non-default JSON values are preserved when CLI flags stay unset (None).
    raw["split_scale_max_clamp_delta"] = 2
    raw["split_scale_max_clamped_scales"] = 12
    custom_path = tmp_path / "custom_split.json"
    custom_path.write_text(json.dumps(raw))
    loaded_custom = _load_sm103_config(custom_path, _DEFAULT_PARAMETERS, context=65536)
    assert loaded_custom.split_scale_max_clamp_delta == 2
    assert loaded_custom.split_scale_max_clamped_scales == 12

    # Explicit CLI values equal to the fallback defaults (1, 8) still override custom JSON values.
    from ignition.cli import parse_args, preparation
    from ignition.cli.config import Configuration
    from hyperflare_recipes.recipes import ResolvedModel, recipes

    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text("")
    configuration = Configuration.load(cfg_path)
    model = ResolvedModel(RECIPE, RECIPE.checkpoints[0])
    cli_args = parse_args(
        [
            "export",
            "ergo-parallax",
            "--gpus",
            "0",
            "--sm103-config",
            str(custom_path),
            "--sm103-split-scale-max-clamp-delta",
            "1",
            "--sm103-split-scale-max-clamped-scales",
            "8",
        ],
        recipes=recipes(),
    )
    cli_params = preparation.resolve_parameters(model, cli_args, configuration)
    assert cli_params.sm103_split_scale_max_clamp_delta == 1
    assert cli_params.sm103_split_scale_max_clamped_scales == 8
    loaded_explicit_override = _load_sm103_config(custom_path, cli_params, context=65536)
    assert loaded_explicit_override.split_scale_max_clamp_delta == 1
    assert loaded_explicit_override.split_scale_max_clamped_scales == 8

    # Staging helpers reject undersized output capacities before kernel launch.
    from hyperflare_recipes.components.ergo_window_stage import stage_local_kv_verify, stage_paged_tail_kv

    dummy_meta = SimpleNamespace(starts=torch.zeros((2,), dtype=torch.int32))
    with pytest.raises(ValueError, match="must be at least window"):
        stage_local_kv_verify(
            torch.empty((2, 512, 8, 128), dtype=torch.float8_e4m3fn),
            torch.empty((2, 512, 8, 128), dtype=torch.float8_e4m3fn),
            torch.empty((4, 8, 128), dtype=torch.bfloat16),
            torch.empty((4, 8, 128), dtype=torch.bfloat16),
            dummy_meta,
            (2, 256, 8, 128),
        )
    with pytest.raises(ValueError, match="must be at least page_tokens"):
        stage_paged_tail_kv(
            torch.empty((2, 128, 8, 128), dtype=torch.bfloat16),
            torch.empty((2, 128, 8, 128), dtype=torch.bfloat16),
            torch.empty((4, 8, 128), dtype=torch.bfloat16),
            torch.empty((4, 8, 128), dtype=torch.bfloat16),
            dummy_meta,
            0,
        )

    # FlashInfer alpha-cache priming degrades cleanly if symbol disappears and fails on incompatible types.
    import flashinfer.gemm as fi_gemm

    monkeypatch.setattr(fi_gemm, "gemm_mm_fp4_cute_dsl", SimpleNamespace(), raising=False)
    _prime_flashinfer_cute_dsl_alpha_one(torch.device("cpu"))

    monkeypatch.setattr(
        fi_gemm, "gemm_mm_fp4_cute_dsl", SimpleNamespace(_CUTE_DSL_ALPHA_ONE_CACHE=[]), raising=False
    )
    with pytest.raises(RuntimeError, match="unexpected type list"):
        _prime_flashinfer_cute_dsl_alpha_one(torch.device("cpu"))
