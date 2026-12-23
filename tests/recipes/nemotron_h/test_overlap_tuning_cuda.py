# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity, CUDAGraph, CoreStorage, and VRAM-release tests for Nemotron-H overlap tuning."""

from __future__ import annotations

import gc
import os
import weakref

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires FLARE_RUN_CUDA_TESTS=1 and an assigned CUDA device",
)


def _synthetic_mamba_config(*, hidden=1024, heads=32, dim=64, dstate=128, groups=4):
    from hyperflare_recipes.recipes.nemotron_h.config import ModelConfig
    from hyperflare_recipes.recipes.nemotron_h.draft_config import DraftConfig

    raw = {
        "model_type": "nemotron_h_omni",
        "architectures": ["NemotronH_Omni_Reasoning_V3"],
        "img_context_token_id": 1,
        "eos_token_id": 2,
        "vision_config": {},
        "llm_config": {
            "model_type": "nemotron_h",
            "hidden_size": hidden,
            "vocab_size": 1024,
            "mamba_num_heads": heads,
            "mamba_head_dim": dim,
            "ssm_state_size": dstate,
            "n_groups": groups,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "moe_latent_size": 256,
            "moe_shared_expert_intermediate_size": 512,
            "max_position_embeddings": 4096,
            "mamba_hidden_act": "silu",
            "mlp_hidden_act": "relu2",
            "use_bias": False,
            "mlp_bias": False,
            "attention_bias": False,
            "use_conv_bias": True,
            "conv_kernel": 4,
            "n_group": 1,
            "topk_group": 1,
            "norm_topk_prob": True,
            "residual_in_fp32": False,
            "tie_word_embeddings": False,
            "sliding_window": None,
            "layer_norm_epsilon": 1e-5,
            "layers_block_type": ["mamba"],
        },
    }
    cfg = ModelConfig.from_dict(raw)
    draft_raw = {
        "hidden_size": hidden,
        "intermediate_size": hidden * 2,
        "num_hidden_layers": 1,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "sliding_window": 64,
        "block_size": 8,
        "dflash_config": {
            "mask_token_id": 0,
            "target_layer_ids": [0],
            "conv_kernel_size": 2,
            "conv_group_size": 16,
        },
    }
    del draft_raw, DraftConfig
    return cfg


def _synthetic_mamba_weights(cfg, device):
    width = cfg.mamba_width
    channels = cfg.convolution_width
    heads = cfg.text["mamba_num_heads"]
    torch.manual_seed(41)
    return {
        "input": {
            "gate": (torch.randn((width, cfg.hidden), dtype=torch.bfloat16) * 0.05).to(
                device
            ),
            "xbc_dt": (
                torch.randn((channels + heads, cfg.hidden), dtype=torch.bfloat16) * 0.05
            ).to(device),
        },
        "output": (torch.randn((cfg.hidden, width), dtype=torch.bfloat16) * 0.05).to(
            device
        ),
        "convolution": (torch.randn((channels, 4), dtype=torch.bfloat16) * 0.1).to(
            device
        ),
        "convolution_bias": (torch.randn((channels,), dtype=torch.bfloat16) * 0.02).to(
            device
        ),
        "A": (-torch.rand((heads,), dtype=torch.float32) - 0.5).to(device),
        "D": (torch.ones((heads,), dtype=torch.bfloat16) * 0.5).to(device),
        "dt_bias": (torch.full((heads,), -2.0, dtype=torch.bfloat16)).to(device),
        "output_norm": torch.ones((width,), dtype=torch.bfloat16, device=device),
    }


@pytest.mark.parametrize("tokens", [8, 16, 32, 64])
@torch.no_grad()
def test_draft_mlp_overlap_tuning_cuda_parity_graph_and_zero_leak(tokens, tmp_path):
    from hyperflare_recipes.recipes.nemotron_h.dflash import DraftMLP
    from hyperflare_recipes.recipes.nemotron_h.overlap_tuning import (
        OVERLAP_SCHEDULE_OVERLAPPED,
        OVERLAP_SCHEDULE_SERIAL,
        default_draft_mlp_overlap_schedule,
        _projection_overlap_report,
    )
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda:0")
    hidden, inter = 1024, 3072
    torch.manual_seed(101 + tokens)
    w_gate = (torch.randn((inter, hidden), dtype=torch.bfloat16) * 0.05).to(device)
    w_up = (torch.randn((inter, hidden), dtype=torch.bfloat16) * 0.05).to(device)
    w_down = (torch.randn((hidden, inter), dtype=torch.bfloat16) * 0.05).to(device)
    weights = (w_gate, w_up, w_down)
    source = (torch.randn((tokens, hidden), dtype=torch.bfloat16) * 0.2).to(device)

    # 1. effort="off" preserves exact default without registering or racing.
    with RecordedPreparationSession(
        device="cuda:0",
        checkpoint="synthetic-draft-mlp",
        workload_schema="nemotron-h-test",
        numerical_policy="default",
        autotune_effort="off",
        compile_workers=1,
    ) as off_session:
        off_arena = ScratchArena(device, overlap=True)
        off_session.register_scratch(off_arena)
        mlp_off = DraftMLP(
            weights, source, session=off_session, name="mlp_off", workspace=off_arena
        )
        mlp_off.functional(session=off_session)
        off_session.tune()
        off_arena.release_preparation()
        expected_default = default_draft_mlp_overlap_schedule(tokens, device)
        assert mlp_off.overlap_schedule == expected_default
        assert (mlp_off.concurrent_up is not None) is (
            expected_default == OVERLAP_SCHEDULE_OVERLAPPED
        )
        assert _projection_overlap_report(off_session) == []

    # 2. effort="default" races serial vs overlapped via race_compositions, cleans up, and matches FP32 ref.
    with RecordedPreparationSession(
        device="cuda:0",
        checkpoint="synthetic-draft-mlp",
        workload_schema="nemotron-h-test",
        numerical_policy="default",
        autotune_effort="default",
        compile_workers=1,
    ) as session:
        arena = ScratchArena(device, overlap=True)
        session.register_scratch(arena)
        mlp = DraftMLP(
            weights, source, session=session, name="mlp_tuned", workspace=arena
        )
        assert mlp._overlap_owner is not None
        owner_ref = weakref.ref(mlp._overlap_owner)
        mlp.functional(session=session)
        session.tune()
        arena.release_preparation()

        report = _projection_overlap_report(session)
        assert len(report) == 1
        assert report[0]["implementation"] in (
            OVERLAP_SCHEDULE_SERIAL,
            OVERLAP_SCHEDULE_OVERLAPPED,
        )
        assert report[0]["source"] in ("tuned", "cached")
        assert mlp.overlap_schedule == report[0]["implementation"]
        assert mlp._overlap_owner is None
        assert mlp._overlap_handle is None

        gc.collect()
        if mlp.overlap_schedule == OVERLAP_SCHEDULE_SERIAL:
            assert mlp.concurrent_up is None
            assert owner_ref() is None
        else:
            assert mlp.concurrent_up is not None
            assert owner_ref() is mlp.concurrent_up

        forward = compile_forward(lambda: mlp(source))
        forward()
        session.freeze()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            actual = forward()
        torch.cuda.synchronize(device)
        allocated = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == allocated

        expected = F.linear(
            (
                F.silu(F.linear(source.float(), w_gate.float()))
                * F.linear(source.float(), w_up.float())
            )
            .bfloat16()
            .float(),
            w_down.float(),
        ).bfloat16()
        rel_l2 = (actual.float() - expected.float()).norm() / expected.float().norm()
        assert rel_l2 < 0.01, f"DraftMLP tokens={tokens} rel_l2={rel_l2.item():.6f}"
        graph.reset()


@pytest.mark.parametrize(
    "mode,tokens,sequences",
    [
        ("decode", 1, 1),
        ("decode", 16, 16),
        ("decode", 32, 32),
        ("decode", 64, 64),
        ("prefill", 64, 1),
    ],
)
@torch.no_grad()
def test_prepared_mamba_overlap_tuning_cuda_parity_graph_and_state_restore(
    mode, tokens, sequences, tmp_path
):
    from hyperflare_recipes.components.recurrent import DeltaMetadata, DeltaState
    from hyperflare_recipes.recipes.nemotron_h.mamba import PreparedMamba
    from hyperflare_recipes.recipes.nemotron_h.overlap_tuning import (
        OVERLAP_SCHEDULE_OVERLAPPED,
        OVERLAP_SCHEDULE_SERIAL,
        default_mamba_overlap_schedule,
        _projection_overlap_report,
    )
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda:0")
    cfg = _synthetic_mamba_config(hidden=1024, heads=32, dim=64, dstate=128, groups=4)
    weights = _synthetic_mamba_weights(cfg, device)
    torch.manual_seed(201 + tokens)
    source = (torch.randn((tokens, cfg.hidden), dtype=torch.bfloat16) * 0.15).to(device)
    slots = sequences + 2
    state = DeltaState(
        convolution=(
            torch.randn((slots, cfg.convolution_width, 3), dtype=torch.bfloat16) * 0.1
        ).to(device),
        recurrent=(torch.randn((slots, 32, 64, 128), dtype=torch.bfloat16) * 0.1).to(
            device
        ),
    )
    state.convolution[0].zero_()
    state.recurrent[0].zero_()
    orig_conv = state.convolution.clone()
    orig_ssm = state.recurrent.clone()

    meta = DeltaMetadata.allocate(sequences, device)
    if mode == "prefill":
        meta.query_start_loc[1] = tokens
        meta.convolution_slots[0] = 1
        meta.initial_state_indices[0] = 1
        meta.final_state_indices[0] = 1
    else:
        meta.query_start_loc.copy_(
            torch.arange(sequences + 1, dtype=torch.int32, device=device)
        )
        slot_ids = torch.arange(1, sequences + 1, dtype=torch.int64, device=device)
        meta.convolution_slots.copy_(slot_ids)
        meta.initial_state_indices.copy_(slot_ids)
        meta.final_state_indices.copy_(slot_ids)
    meta.fresh.zero_()
    meta.accepted_tokens.fill_(1)
    meta.num_seqs.fill_(sequences)
    meta.num_tokens.fill_(tokens)

    # 1. Serial reference via effort="off" + overlap=False
    with RecordedPreparationSession(
        device="cuda:0",
        checkpoint="synthetic-mamba",
        workload_schema="nemotron-h-test",
        numerical_policy="default",
        autotune_effort="off",
        compile_workers=1,
    ) as ref_session:
        ref_arena = ScratchArena(device, overlap=False)
        ref_session.register_scratch(ref_arena)
        ref_blk = PreparedMamba(
            weights,
            source,
            state,
            meta,
            cfg,
            mode=mode,
            session=ref_session,
            name="ref_mamba",
            workspace=ref_arena,
        )
        ref_blk.functional(session=ref_session)
        ref_session.tune()
        ref_arena.release_preparation()
        assert ref_blk.concurrent_gate is None
        assert _projection_overlap_report(ref_session) == []
        ref_fwd = compile_forward(lambda: ref_blk(source, meta, state))
        state.convolution.copy_(orig_conv)
        state.recurrent.copy_(orig_ssm)
        expected = ref_fwd().clone()
        expected_conv = state.convolution.clone()
        expected_ssm = state.recurrent.clone()

    # 2. effort="off" with overlap=True preserves exact capability defaults
    state.convolution.copy_(orig_conv)
    state.recurrent.copy_(orig_ssm)
    with RecordedPreparationSession(
        device="cuda:0",
        checkpoint="synthetic-mamba",
        workload_schema="nemotron-h-test",
        numerical_policy="default",
        autotune_effort="off",
        compile_workers=1,
    ) as off_session:
        off_arena = ScratchArena(device, overlap=True)
        off_session.register_scratch(off_arena)
        off_blk = PreparedMamba(
            weights,
            source,
            state,
            meta,
            cfg,
            mode=mode,
            session=off_session,
            name="off_mamba",
            workspace=off_arena,
        )
        off_blk.functional(session=off_session)
        off_session.tune()
        off_arena.release_preparation()
        exp_default = default_mamba_overlap_schedule(tokens, device)
        assert off_blk.overlap_schedule == exp_default
        assert (off_blk.concurrent_gate is not None) is (
            exp_default == OVERLAP_SCHEDULE_OVERLAPPED
        )
        assert _projection_overlap_report(off_session) == []

    # 3. effort="default" races serial vs overlapped, restores state byte-for-byte, and matches serial ref
    state.convolution.copy_(orig_conv)
    state.recurrent.copy_(orig_ssm)
    with RecordedPreparationSession(
        device="cuda:0",
        checkpoint="synthetic-mamba",
        workload_schema="nemotron-h-test",
        numerical_policy="default",
        autotune_effort="default",
        compile_workers=1,
    ) as session:
        arena = ScratchArena(device, overlap=True)
        session.register_scratch(arena)
        blk = PreparedMamba(
            weights,
            source,
            state,
            meta,
            cfg,
            mode=mode,
            session=session,
            name="tuned_mamba",
            workspace=arena,
        )
        assert blk._overlap_owner is not None
        owner_ref = weakref.ref(blk._overlap_owner)
        blk.functional(session=session)
        session.tune()
        arena.release_preparation()

        # Borrowed state must be restored byte-for-byte after session.tune()!
        assert torch.equal(state.convolution, orig_conv)
        assert torch.equal(state.recurrent, orig_ssm)

        report = _projection_overlap_report(session)
        assert len(report) == 1
        assert report[0]["implementation"] in (
            OVERLAP_SCHEDULE_SERIAL,
            OVERLAP_SCHEDULE_OVERLAPPED,
        )
        assert report[0]["source"] in ("tuned", "cached")
        assert blk.overlap_schedule == report[0]["implementation"]
        assert blk._overlap_owner is None
        assert blk._overlap_handle is None
        assert blk._trial_state is None
        assert blk._trial_records is None

        gc.collect()
        if blk.overlap_schedule == OVERLAP_SCHEDULE_SERIAL:
            assert blk.concurrent_gate is None
            assert owner_ref() is None
        else:
            assert blk.concurrent_gate is not None
            assert owner_ref() is blk.concurrent_gate

        forward = compile_forward(lambda: blk(source, meta, state))
        forward()
        session.freeze()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            actual = forward()
        state.convolution.copy_(orig_conv)
        state.recurrent.copy_(orig_ssm)
        torch.cuda.synchronize(device)
        allocated = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == allocated

        rel_l2 = (actual.float() - expected.float()).norm() / (
            expected.float().norm() + 1e-6
        )
        assert rel_l2 < 0.01, (
            f"PreparedMamba {mode} tokens={tokens} rel_l2={rel_l2.item():.6f}"
        )
        torch.testing.assert_close(
            state.convolution, expected_conv, rtol=1e-2, atol=1e-2
        )
        ssm_l2 = (state.recurrent.float() - expected_ssm.float()).norm() / (
            expected_ssm.float().norm() + 1e-6
        )
        assert ssm_l2 < 0.01
        graph.reset()


@pytest.mark.parametrize("batch,width", [(1, 8), (2, 8), (4, 8)])
@torch.no_grad()
def test_prepared_mamba_verify_overlap_tuning_cuda(batch, width, tmp_path):
    from dataclasses import replace

    from hyperflare_recipes.components.mamba_speculation import PreparedMambaReplay
    from hyperflare_recipes.components.recurrent import DeltaMetadata
    from hyperflare_recipes.recipes.nemotron_h.draft_config import DraftConfig
    from hyperflare_recipes.recipes.nemotron_h.mamba import PreparedMamba
    from hyperflare_recipes.recipes.nemotron_h.overlap_tuning import (
        OVERLAP_SCHEDULE_OVERLAPPED,
        OVERLAP_SCHEDULE_SERIAL,
        _projection_overlap_report,
    )
    from hyperflare_recipes.recipes.nemotron_h.pool import REPLAY_RING, ContinuationPool
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda:0")
    base_cfg = _synthetic_mamba_config(
        hidden=1024, heads=16, dim=64, dstate=128, groups=4
    )
    draft_cfg = DraftConfig(
        {
            "hidden_size": 1024,
            "intermediate_size": 2048,
            "num_hidden_layers": 1,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "sliding_window": 64,
            "block_size": width,
            "dflash_config": {
                "mask_token_id": 0,
                "target_layer_ids": [0],
                "conv_kernel_size": 2,
                "conv_group_size": 16,
            },
        }
    )
    cfg = replace(base_cfg, draft=draft_cfg)
    weights = _synthetic_mamba_weights(cfg, device)
    tokens = batch * width
    pool = ContinuationPool.for_model(cfg, batch + 2, 2, device)
    state = pool.recurrent(0)
    state.convolution[1:].normal_(std=0.1)
    state.recurrent[1:].normal_(std=0.1)
    orig_backing = pool.backing.clone()

    torch.manual_seed(301 + tokens)
    source = (torch.randn((tokens, cfg.hidden), dtype=torch.bfloat16) * 0.15).to(device)
    meta = DeltaMetadata.allocate(batch, device)
    meta.query_start_loc.copy_(
        torch.arange(batch + 1, dtype=torch.int32, device=device) * width
    )
    slot_ids = torch.arange(1, batch + 1, dtype=torch.int64, device=device)
    meta.convolution_slots.copy_(slot_ids)
    meta.initial_state_indices.copy_(slot_ids)
    meta.final_state_indices.copy_(slot_ids)
    meta.fresh.zero_()
    meta.accepted_tokens.fill_(1)
    meta.num_seqs.fill_(batch)
    meta.num_tokens.fill_(tokens)
    rows = slot_ids.clone()
    lengths = torch.full((batch,), width, dtype=torch.int32, device=device)

    replay = PreparedMambaReplay(
        pool.backing,
        pool.layout,
        [
            tuple(
                pool.layout.region("layer0." + f)
                for f in ("recurrent", "replay_x", "replay_b", "replay_dt")
            )
        ],
        weights["A"][None],
        ring_region=pool.layout.region("mamba_ring_start"),
        count_region=pool.layout.region("mamba_pending_count"),
        ring_length=REPLAY_RING,
    )

    with RecordedPreparationSession(
        device="cuda:0",
        checkpoint="synthetic-mamba-verify",
        workload_schema="nemotron-h-test",
        numerical_policy="default",
        autotune_effort="default",
        compile_workers=1,
    ) as session:
        arena = ScratchArena(device, overlap=True)
        session.register_scratch(arena)
        blk = PreparedMamba(
            weights,
            source,
            state,
            meta,
            cfg,
            mode="verify",
            session=session,
            name="verify_mamba",
            workspace=arena,
            replay=replay,
            records=pool.replay_records(0),
            verification_width=width,
        )
        blk.functional(session=session)
        session.tune()
        arena.release_preparation()

        assert torch.equal(pool.backing, orig_backing)
        report = _projection_overlap_report(session)
        assert len(report) == 1
        assert report[0]["implementation"] in (
            OVERLAP_SCHEDULE_SERIAL,
            OVERLAP_SCHEDULE_OVERLAPPED,
        )
        assert blk._overlap_owner is None
        assert blk._trial_state is None
        assert blk._trial_records is None

        def run_verify():
            rs = replay.prepare(rows, lengths, width=width)
            return blk(
                source, meta, state, records=pool.replay_records(0), replay_state=rs
            )

        forward = compile_forward(run_verify)
        forward()
        session.freeze()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            actual = forward()
        pool.backing.copy_(orig_backing)
        torch.cuda.synchronize(device)
        allocated = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == allocated
        assert torch.isfinite(actual).all()
        graph.reset()


@torch.no_grad()
def test_overlap_tuning_core_storage_transient_no_retained_leak_cuda(tmp_path):
    from hyperflare_recipes.recipes.nemotron_h.dflash import DraftMLP
    from hyperflare_recipes.recipes.nemotron_h.overlap_tuning import (
        _projection_overlap_report,
    )
    from ignition.preparation.core_storage import CoreStorage
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    device = torch.device("cuda:0")
    hidden, inter, tokens = 1024, 3072, 32
    torch.manual_seed(404)
    weights = (
        (torch.randn((inter, hidden), dtype=torch.bfloat16) * 0.05).to(device),
        (torch.randn((inter, hidden), dtype=torch.bfloat16) * 0.05).to(device),
        (torch.randn((hidden, inter), dtype=torch.bfloat16) * 0.05).to(device),
    )
    source = (torch.randn((tokens, hidden), dtype=torch.bfloat16) * 0.2).to(device)

    with CoreStorage(device=0) as core_storage:
        with RecordedPreparationSession(
            device="cuda:0",
            checkpoint="synthetic-core-storage",
            workload_schema="nemotron-h-test",
            numerical_policy="default",
            autotune_effort="default",
            compile_workers=1,
            benchmark_storage=core_storage,
        ) as session:
            arena = ScratchArena(device, overlap=True)
            session.register_scratch(arena)
            mlp = DraftMLP(
                weights, source, session=session, name="cs_mlp", workspace=arena
            )
            mlp.functional(session=session)
            with core_storage.transient():
                session.tune()
            arena.release_preparation()
            report = _projection_overlap_report(session)
            assert len(report) == 1
            assert mlp._overlap_owner is None
            out = mlp(source)
            torch.cuda.synchronize(device)
            assert torch.isfinite(out).all()
