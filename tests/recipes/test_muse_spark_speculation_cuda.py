# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tentative target attention commits accepted prefixes without corrupting circular history."""

import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.muse_spark.attention import AttentionScratch, PreparedAttention
from hyperflare_recipes.recipes.muse_spark.pool import ContinuationPool

from .test_muse_spark_attention import configuration

pytestmark = pytest.mark.skipif(os.environ.get('FLARE_RUN_CUDA_TESTS') != '1',
                               reason='requires an explicitly assigned CUDA device')


@pytest.mark.parametrize('window', [-1, 2048])
@torch.no_grad()
def test_verify_accepted_prefix_then_decode(window):
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from transformers.models.muse_spark.modeling_muse_spark import MuseSparkRMSNorm

    device, shard = torch.device('cuda', 0), TensorParallelShard(0, 1)
    torch.manual_seed(17031)
    config = configuration(window)
    pool = ContinuationPool.allocate(config, shard, 6, 80, device)
    weights = SimpleNamespace(qkv=torch.randn(2304, 128, device=device).bfloat16() * .025,
                              output=torch.randn(128, 1024, device=device).bfloat16() * .025)
    source = torch.randn(32, 128, device=device).bfloat16()
    metadata = Metadata.allocate(32, 4, 20, device, max_query_tokens=8)
    decode_metadata = Metadata.allocate(4, 4, 20, device)
    starts = torch.tensor([127, 2047, 2048, 2049], device=device)
    states = torch.arange(1, 5, device=device)
    pages = torch.arange(80, device=device, dtype=torch.int32).view(4, 20)
    lengths = torch.tensor([8, 0, 3, 8], device=device, dtype=torch.int32)
    accepted = torch.tensor([1, 0, 2, 8], device=device)
    metadata.set(starts, lengths, states, pages, torch.zeros(4, 8, device=device, dtype=torch.int64),
                 torch.tensor([4], device=device))
    decode_lengths = torch.tensor([1, 0, 1, 1], device=device, dtype=torch.int32)
    decode_metadata.set(starts + accepted, decode_lengths, states, pages,
                        torch.zeros(4, 1, device=device, dtype=torch.int64), torch.tensor([4], device=device))
    with RecordedPreparationSession(device=device, checkpoint='muse-target-verify',
            workload_schema='muse-target-verify', numerical_policy='default', compile_workers=1) as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        scratch = AttentionScratch.allocate(config, shard, 32, device, requests=4)
        decode_scratch = AttentionScratch.allocate(config, shard, 4, device, requests=4)
        attention = PreparedAttention(0, weights, config, shard, source, scratch, metadata, pool,
            mode='verify', runtime=None, coordinator=None, session=session, name='verify', workspace=arena)
        decode = PreparedAttention(0, weights, config, shard, source[:4], decode_scratch, decode_metadata, pool,
            mode='decode', runtime=None, coordinator=None, session=session, name='decode', workspace=arena)
        session.tune()
        verify_out = torch.empty_like(source)
        retained_k = torch.empty_like(scratch.key)
        retained_v = torch.empty_like(scratch.value)
        decode_out = torch.empty_like(source[:4])

        def run_verify():
            out, rec = attention(source, metadata)
            verify_out.copy_(out)
            if rec is not None:
                retained_k.copy_(rec[0])
                retained_v.copy_(rec[1])

        forwards = [compile_forward(run_verify),
                    compile_forward(lambda: attention.commit(accepted, (retained_k, retained_v), metadata)),
                    compile_forward(lambda: decode_out.copy_(decode(source[:4], decode_metadata)[0]))]
        graphs = []
        for index, forward in enumerate(forwards):
            forward()
            if index == 1 and window < 0:
                graphs.append(None)
                continue
            graph = torch.cuda.CUDAGraph()
            with session.capture(), torch.cuda.graph(graph):
                forward()
            graphs.append(graph)
        session.freeze()
        for kind in ('key', 'value'):
            cache = pool.cache(0, kind)
            cache.copy_(torch.randn(cache.shape, device=device).clamp(-448, 448) * .3)
        before = {kind: pool.cache(0, kind).clone() for kind in ('key', 'value')}
        scratch.key.fill_(float('nan'))
        scratch.value.fill_(float('nan'))
        scratch.output.fill_(float('nan'))
        graphs[0].replay()
        torch.cuda.synchronize()
        norm = MuseSparkRMSNorm(eps=1e-5, with_scale=False)
        projected = source @ weights.qkv.T
        q_all, k_all, v_all, gate_all = projected.split((1024, 128, 128, 1024), -1)
        q_all = norm(q_all.view(32, 16, 64)) * config.text['qk_scale_factor']
        k_all, v_all = norm(k_all.view(32, 2, 64)), v_all.view(32, 2, 64)
        if window > 0:
            from transformers.models.muse_spark.modeling_muse_spark import apply_rotary_pos_emb

            inv = 1 / (500000 ** (torch.arange(0, 64, 2, device=device).float() / 64))
            freq = metadata.positions.clamp_min(0).float()[:, None] * inv
            cos, sin = torch.cat((freq, freq), -1).cos().bfloat16(), torch.cat((freq, freq), -1).sin().bfloat16()
            q_ref, k_ref = apply_rotary_pos_emb(q_all.transpose(0, 1)[None], k_all.transpose(0, 1)[None], cos[None], sin[None])
            q_all, k_all = q_ref[0].transpose(0, 1), k_ref[0].transpose(0, 1)
        produced = {kind: values.clamp(-448, 448).to(pool.cache(0, kind).dtype)
                    for kind, values in (('key', retained_k if window > 0 else k_all),
                                         ('value', retained_v if window > 0 else v_all))}
        packed = 0
        for row, length in enumerate(lengths.tolist()):
            if not length:
                continue
            start = int(starts[row])
            prefix = torch.arange(max(0, start - window) if window > 0 else 0, start, device=device)
            histories = []
            for kind in before:
                previous = (before[kind][row + 1] if window > 0
                            else before[kind][row * 20:(row + 1) * 20].flatten(0, 1))
                history = previous[prefix % window if window > 0 else prefix].float()
                histories.append(torch.cat((history, produced[kind][packed:packed + length].float())).repeat_interleave(8, 1))
            key, value = histories
            positions = torch.cat((prefix, start + torch.arange(length, device=device)))
            ends = start + torch.arange(length, device=device) + 1
            valid = positions[None] < ends[:, None]
            if window > 0:
                valid &= positions[None] >= (ends - window)[:, None]
            scores = torch.einsum('qhd,thd->hqt', q_all[packed:packed + length].float(), key) / 8
            attended = torch.einsum('hqt,thd->qhd', scores.masked_fill(~valid[None], -float('inf')).softmax(-1), value).bfloat16()
            gate = gate_all[packed:packed + length].view(length, 16, 64)
            expected = (norm(attended) * gate.sigmoid()).flatten(1) @ weights.output.T
            torch.testing.assert_close(verify_out[packed:packed + length], expected, atol=.02, rtol=.04)
            packed += length
        if window > 0:
            for kind in before:
                assert torch.equal(pool.cache(0, kind), before[kind])
        if graphs[1] is not None:
            graphs[1].replay()
        torch.cuda.synchronize()
        packed = 0
        for row, (length, count) in enumerate(zip(lengths.tolist(), accepted.tolist(), strict=True)):
            for kind in before:
                cache = pool.cache(0, kind)
                previous = before[kind][row + 1] if window > 0 else before[kind][row * 20:(row + 1) * 20].flatten(0, 1)
                actual = cache[row + 1] if window > 0 else cache[row * 20:(row + 1) * 20].flatten(0, 1)
                expected = previous.clone()
                positions = torch.arange(int(starts[row]), int(starts[row]) + count, device=device)
                expected[positions % window if window > 0 else positions] = produced[kind][packed:packed + count]
                if window > 0 or not length:
                    assert torch.equal(actual, expected)
                else:
                    assert torch.equal(actual[:int(starts[row]) + count], expected[:int(starts[row]) + count])
            packed += length
        committed = {kind: pool.cache(0, kind).clone() for kind in before}
        allocated = torch.cuda.memory_stats()
        graphs[2].replay()
        torch.cuda.synchronize()
        after = torch.cuda.memory_stats()
        for key in ('allocation.all.allocated', 'allocation.all.freed', 'segment.all.allocated', 'segment.all.freed'):
            assert allocated[key] == after[key]
        packed = 0
        for row, live in enumerate(decode_lengths.tolist()):
            if not live:
                for kind in before:
                    actual = pool.cache(0, kind)[row + 1] if window > 0 else pool.cache(0, kind)[row * 20:(row + 1) * 20]
                    previous = committed[kind][row + 1] if window > 0 else committed[kind][row * 20:(row + 1) * 20]
                    assert torch.equal(actual, previous)
                continue
            end = int(starts[row] + accepted[row]) + 1
            positions = torch.arange(max(0, end - window) if window > 0 else 0, end, device=device)
            histories = []
            for kind in before:
                cache = pool.cache(0, kind)
                history = cache[row + 1] if window > 0 else cache[row * 20:(row + 1) * 20].flatten(0, 1)
                histories.append(history[positions % window if window > 0 else positions].repeat_interleave(8, 1).float())
            key, value = histories
            dec_proj = source[:4] @ weights.qkv.T
            dec_q, _, _, dec_gate = dec_proj.split((1024, 128, 128, 1024), -1)
            dec_q = norm(dec_q.view(4, 16, 64)) * config.text['qk_scale_factor']
            if window > 0:
                from transformers.models.muse_spark.modeling_muse_spark import apply_rotary_pos_emb

                inv = 1 / (500000 ** (torch.arange(0, 64, 2, device=device).float() / 64))
                freq = decode_metadata.positions.clamp_min(0).float()[:, None] * inv
                cos, sin = torch.cat((freq, freq), -1).cos().bfloat16(), torch.cat((freq, freq), -1).sin().bfloat16()
                dec_q = apply_rotary_pos_emb(dec_q.transpose(0, 1)[None], dec_q.transpose(0, 1)[None], cos[None], sin[None])[0][0].transpose(0, 1)
            scores = torch.einsum('hd,thd->ht', dec_q[packed].float(), key) / 8
            attended = torch.einsum('ht,thd->hd', scores.softmax(-1), value).bfloat16()
            expected = (norm(attended) * dec_gate[packed].view(16, 64).sigmoid()).flatten() @ weights.output.T
            torch.testing.assert_close(decode_out[packed], expected, atol=.02, rtol=.04)
            packed += 1
        for graph in graphs:
            if graph is not None:
                graph.reset()
