# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Recipe gating, Triton kernel parity, and multi-rank equivalence for Kimi row-sharded prefill."""

from dataclasses import replace
import threading
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.recipes.kimi3 import decoder as kimi_decoder
from hyperflare_recipes.recipes.kimi3 import pointwise as kimi_pointwise
from hyperflare_recipes.recipes.kimi3 import residual as kimi_residual
from hyperflare_recipes.recipes.kimi3.bootstrap import PreparationConfig
from hyperflare_recipes.recipes.kimi3.decoder import PreparedDecoder, PreparedLatentMoE, PreparedMLP
from hyperflare_recipes.recipes.kimi3.recipe import RECIPE as KIMI3_RECIPE
from hyperflare_recipes.recipes.kimi31.recipe import RECIPE as KIMI31_RECIPE
from ignition.errors import UsageError
from ignition.planning import Gpu, plan as derive_plan


def _gpus(count=16, capability=(12, 0)):
    return tuple(
        Gpu(
            index=i,
            name="RTX PRO 6000" if capability == (12, 0) else "B300",
            uuid=f"GPU-{i}",
            free_bytes=102 << 30,
            total_bytes=102 << 30,
            capability=capability,
        )
        for i in range(count)
    )


def test_kimi_recipes_gate_row_shard_prefill_to_tp16_sm120():
    assert KIMI3_RECIPE.parameters.row_shard_prefill_world_sizes == (16,)
    assert KIMI31_RECIPE.parameters.row_shard_prefill_world_sizes == (16,)

    checkpoint = KIMI31_RECIPE.checkpoints[0]
    row_shard_params = replace(
        KIMI31_RECIPE.parameters,
        max_concurrency=1,
        speculation=None,
        row_shard_prefill=True,
        online_mxfp8=replace(KIMI31_RECIPE.parameters.online_mxfp8, enabled=True),
        vision=replace(KIMI31_RECIPE.parameters.vision, language_model_only=True),
    )
    p = derive_plan(
        KIMI31_RECIPE,
        checkpoint,
        _gpus(16, (12, 0)),
        selected=None,
        parameters=row_shard_params,
        reserve_bytes=0,
    )
    assert p.parameters.row_shard_prefill is True
    assert PreparationConfig().row_shard_prefill is False
    assert PreparationConfig(parameters=row_shard_params).row_shard_prefill is True

    with pytest.raises(UsageError, match="SM103"):
        derive_plan(
            KIMI31_RECIPE,
            checkpoint,
            _gpus(16, (10, 3)),
            selected=None,
            parameters=row_shard_params,
            reserve_bytes=0,
        )

    with pytest.raises(TypeError, match="row_shard_prefill must be a boolean"):
        replace(KIMI31_RECIPE.parameters, row_shard_prefill=1)


def test_rms_norm_rows_and_scale_columns_match_rms_norm_columns_bit_exact():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    device = torch.device("cuda:0")
    g = torch.Generator(device=device).manual_seed(77)
    rows, width, world = 128, 3584, 16
    c = width // world
    eps = 1e-6
    x = torch.randn((rows, width), dtype=torch.bfloat16, device=device, generator=g)
    full_weight = torch.randn((width,), dtype=torch.bfloat16, device=device, generator=g)

    normed = torch.empty_like(x)
    kimi_pointwise.rms_norm_rows(x, normed, eps)

    for rank in range(world):
        begin = torch.tensor([rank * c], dtype=torch.int32, device=device)
        w_shard = full_weight[rank * c : (rank + 1) * c].contiguous()
        ref = torch.empty((rows, c), dtype=torch.bfloat16, device=device)
        kimi_pointwise.rms_norm_columns(x, w_shard, ref, eps, begin=begin)

        actual = torch.empty((rows, c), dtype=torch.bfloat16, device=device)
        kimi_pointwise.scale_columns(normed[:, rank * c : (rank + 1) * c].contiguous(), w_shard, actual)
        assert torch.equal(actual, ref), f"mismatch on rank {rank}"


def _cpu_mix(self, delta, mode, *, sources, write, score, norm, eps, output_eps,
             mixture=None, output=None, reduction_choice=None, addend=None):
    assert reduction_choice is None and addend is None
    if mode == kimi_residual.REPLACE:
        current = delta.clone()
    elif mode == kimi_residual.ADD:
        current = (self.prefix.float() + delta.float()).to(self.prefix.dtype)
    else:
        current = self.prefix.clone()
    if mode != kimi_residual.KEEP:
        self.prefix.copy_(current)
    if write >= 0:
        self.blocks[:, write].copy_(current)
    if sources == 0:
        mixed = current.float()
    else:
        stack = torch.cat((self.blocks[:, :sources].float(), current.float().unsqueeze(1)), dim=1)
        scale = torch.rsqrt((stack * stack).mean(dim=-1, keepdim=True) + eps)
        scores = (stack * score[None, None, :]).sum(dim=-1) * scale.squeeze(-1)
        weights = torch.softmax(scores, dim=-1)
        mixed = (weights.unsqueeze(-1) * stack).sum(dim=1).to(self.prefix.dtype).float()
    if mixture is not None:
        mixture.copy_(mixed.to(mixture.dtype))
    normalized = (mixed * torch.rsqrt((mixed * mixed).mean(dim=-1, keepdim=True) + output_eps)).to(self.prefix.dtype)
    result = (norm.float() * normalized.float()).to(self.prefix.dtype)
    out = self.output if output is None else output
    out.copy_(result)
    return out


def _cpu_rms_norm_columns(source, weight, out, eps, begin=None):
    val = source.float()
    normed = (val * torch.rsqrt((val * val).mean(dim=-1, keepdim=True) + eps)).to(out.dtype)
    offset = 0 if begin is None else int(begin.item())
    cols = normed[:, offset : offset + out.shape[1]]
    out.copy_((cols.float() * weight.float()).to(out.dtype))
    return out


def _cpu_rms_norm_rows(source, out, eps):
    val = source.float()
    out.copy_((val * torch.rsqrt((val * val).mean(dim=-1, keepdim=True) + eps)).to(out.dtype))
    return out


def _cpu_scale_columns(source, weight, out):
    out.copy_((source.float() * weight.float()).to(out.dtype))
    return out


@pytest.mark.parametrize("padding", [0, 3])
@pytest.mark.parametrize("subchunks", [1, 2])
@pytest.mark.parametrize("aux_stream", ["attn_res", "prefix"])
@pytest.mark.parametrize("split_moe,split_kda", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("aux_layers", [(1, 3, 4), ()])
def test_row_sharded_prefill_matches_serial_decoder_bit_exact_across_all_ranks(
    monkeypatch, subchunks, aux_stream, split_moe, split_kda, aux_layers, padding
):
    """Verify exact bit-for-bit parity of row-sharded prefill (M=2, subchunks=1,2) vs serial decoder."""
    monkeypatch.setattr(kimi_residual.ResidualStream, "mix", _cpu_mix)
    monkeypatch.setattr(kimi_decoder, "rms_norm_columns", _cpu_rms_norm_columns)
    monkeypatch.setattr(kimi_decoder, "rms_norm_rows", _cpu_rms_norm_rows)
    monkeypatch.setattr(kimi_decoder, "scale_columns", _cpu_scale_columns)

    torch.manual_seed(1234)
    world = 4  # Four ranks exercise row sharding, reduce-scatter, all-gather, and all-to-all.
    reduce_step = 8  # 2 rows per rank per subchunk
    h = reduce_step * subchunks
    tokens = 2 * h
    live = tokens - padding
    hidden = 16
    latent = 8
    c_local = latent // world
    eps = 1e-5
    block_size = 2
    # The final KDA pair lets a split KDA with a pending tail prepare the next KDA's input.
    layer_kinds = ("kda", "kda", "kda", "dsa", "kda", "kda")

    # Deterministic input embedding shared across ranks.
    embedding_full = torch.randn((tokens, hidden), dtype=torch.bfloat16)
    sample_indices = torch.tensor([0, h - 1, h, live - 1], dtype=torch.int64)

    # Shared layer weights.
    layer_weights = []
    for idx in range(len(layer_kinds)):
        w = {
            "attention_res_score": torch.randn((hidden,), dtype=torch.float32),
            "mlp_res_score": torch.randn((hidden,), dtype=torch.float32),
            "input_layernorm": torch.randn((hidden,), dtype=torch.bfloat16),
            "post_attention_layernorm": torch.randn((hidden,), dtype=torch.bfloat16),
            "attn_in_w": torch.randn((hidden, hidden), dtype=torch.bfloat16) * 0.1,
            "attn_out_w": torch.randn((hidden, hidden), dtype=torch.bfloat16) * 0.1,
            "mlp_w": torch.randn((hidden, hidden), dtype=torch.bfloat16) * 0.1,
            "router_w": torch.randn((hidden, 4), dtype=torch.bfloat16) * 0.1,
            "down_w": torch.randn((hidden, c_local), dtype=torch.bfloat16) * 0.1,
            "shared_w": torch.randn((hidden, hidden), dtype=torch.bfloat16) * 0.1,
            "exp_w": torch.randn((latent, latent), dtype=torch.bfloat16) * 0.1,
            "latent_norm_full": torch.randn((latent,), dtype=torch.bfloat16),
            "up_w_per_rank": [torch.randn((c_local, hidden), dtype=torch.bfloat16) * 0.1 for _ in range(world)],
        }
        layer_weights.append(w)

    output_res_score = torch.randn((hidden,), dtype=torch.float32)
    final_norm = torch.randn((hidden,), dtype=torch.bfloat16)
    head_w = torch.randn((hidden, 12), dtype=torch.bfloat16) * 0.1

    class FakeAttn:
        def __init__(self, w, kind):
            self.w, self.kind = w, kind

        def project_input_chunk(self, x):
            return (x.float() @ self.w["attn_in_w"].float()).to(torch.bfloat16)

        def run_core(self, *args, **kwargs):
            if self.kind == "kda":
                proj = args[0]
                return (proj.float() * 0.5 + 0.1).to(torch.bfloat16)
            hidden_full, proj = args[0], args[1]
            return (proj.float() * 0.5).to(torch.bfloat16), (hidden_full.float() * 0.25).to(torch.bfloat16)

        def project_output_chunk(self, gated):
            return (gated.float() @ self.w["attn_out_w"].float()).to(torch.bfloat16)

        def finish_chunk(self, core, gate):
            return ((core.float() + gate.float()) @ self.w["attn_out_w"].float()).to(torch.bfloat16)

        def __call__(self, x, *args, **kwargs):
            proj = self.project_input_chunk(x)
            if self.kind == "kda":
                return self.project_output_chunk(self.run_core(proj))
            core, gate = self.run_core(x, proj)
            return self.finish_chunk(core, gate)

    class FakeDenseMLP(PreparedMLP):
        def __init__(self, w):
            self.w = w

        def __call__(self, x):
            return (x.float() @ self.w["mlp_w"].float()).to(torch.bfloat16)

    # Execute all ranks concurrently across threads with a shared barrier so every
    # cross-rank collective exchanges tensors between ranks without NCCL or CUDA.
    def run_cluster(row_shard: bool):
        barrier = threading.Barrier(world)
        mailbox = [None] * world

        def cluster_all_reduce(rank, tensor):
            mailbox[rank] = tensor.clone()
            barrier.wait()
            res = sum(t.float() for t in mailbox).to(torch.bfloat16)
            barrier.wait()
            return res

        def cluster_rs(rank, tensor):
            mailbox[rank] = tensor.clone()
            barrier.wait()
            full = sum(t.float() for t in mailbox).to(torch.bfloat16)
            st = tensor.shape[0] // world
            res = full[rank * st : (rank + 1) * st].clone()
            barrier.wait()
            return res

        def cluster_ag(rank, shard):
            mailbox[rank] = shard.clone()
            barrier.wait()
            res = torch.cat(list(mailbox), dim=0)
            barrier.wait()
            return res

        def cluster_a2a(rank, shard):
            mailbox[rank] = shard.clone()
            barrier.wait()
            c = shard.shape[1] // world
            res = torch.cat([t[:, rank * c : (rank + 1) * c] for t in mailbox], dim=0)
            barrier.wait()
            return res

        def cluster_rg(rank, down, logits):
            mailbox[rank] = (down.clone(), logits.clone())
            barrier.wait()
            lat = torch.cat([item[0] for item in mailbox], dim=1)
            log = torch.cat([item[1] for item in mailbox], dim=1)
            barrier.wait()
            return lat, log

        results = [None] * world
        errors = [None] * world

        class _FakeShared:
            concurrent = False

            def __init__(self, weight):
                self.weight = weight

            def __call__(self, x):
                return (x.float() @ self.weight.float()).to(torch.bfloat16)

        def rank_fn(rank):
            try:
                _run_rank(rank)
            except BaseException as exc:
                errors[rank] = exc
                barrier.abort()

        def _run_rank(rank):
            dec = object.__new__(PreparedDecoder)
            dec.weights = SimpleNamespace(
                config=SimpleNamespace(
                    text={"attn_res_block_size": block_size, "rms_norm_eps": eps},
                    layers=layer_kinds,
                ),
                shard=SimpleNamespace(rank=rank, world_size=world),
                output_res_score=output_res_score,
                norm=final_norm,
            )
            dec.mode = "prefill"
            dec.vision_state = None
            dec.tokens = tokens
            dec.hidden = hidden
            dec.sequences = 1
            dec.verification_columns = 1
            dec.shared_index_type = None
            dec.index_shards = None
            dec.replay = None
            dec.scoring = None
            dec.compact_head = False
            dec.row_mixes = None
            dec.residual_blocks = -(-len(layer_kinds) // block_size)
            dec.auxiliary_layers = aux_layers
            dec.auxiliary_stream = aux_stream
            dec.embedding = SimpleNamespace(
                lookup=lambda ids, num_rows: embedding_full,
                gather=lambda local: local,
            )
            dec.head = lambda x: (x.float() @ head_w.float()).to(torch.bfloat16)
            dec.pipeline_chunk = h if row_shard else None
            dec.reduce_step = reduce_step if row_shard else None
            dec.subchunks = subchunks if row_shard else 0
            dec.row_shard_prefill = row_shard
            dec.split_kda = bool(row_shard and split_kda)

            sub_st = reduce_step // world
            if row_shard:
                dec.shard_rows = tuple(
                    torch.cat([
                        torch.arange(
                            half_idx * h + j * reduce_step + rank * sub_st,
                            half_idx * h + j * reduce_step + (rank + 1) * sub_st,
                            dtype=torch.int64,
                        )
                        for j in range(subchunks)
                    ])
                    for half_idx in range(2)
                )
                dec.final_gather = lambda sub, dependencies=(): cluster_ag(rank, sub)
            else:
                dec.shard_rows = None
                dec.final_gather = None

            class FakeConcurrent:
                def __init__(self, fn):
                    self.fn = fn

                def start(self, x, *, dependencies=(), clone=True, anchors=()):
                    out = self.fn(x)
                    return SimpleNamespace(output=out)

                def finish(self, pending, dep):
                    return pending.output

                def __call__(self, x, *, dependencies=()):
                    return self.fn(x)

            class FakeRG:
                def start(self, down, logits, *, dependencies=(), anchors=()):
                    return cluster_rg(rank, down, logits)

                def finish(self, pending, dep):
                    return pending

                def __call__(self, down, logits, *, dependencies=()):
                    return cluster_rg(rank, down, logits)

            router_calls = []

            def route(logits, *, num_valid_tokens):
                rows = logits.shape[0]
                router_calls.append((rows, num_valid_tokens.item()))
                return SimpleNamespace(ids=torch.zeros((rows, 2), dtype=torch.int32), weights=torch.ones((rows, 2)))

            dec.layers = []
            for idx, (w, kind) in enumerate(zip(layer_weights, layer_kinds, strict=True)):
                attn = FakeAttn(w, kind)
                if idx == 0:
                    mlp = FakeDenseMLP(w)
                else:
                    mlp = object.__new__(PreparedLatentMoE)
                    mlp.world = world
                    mlp.latent_width = latent
                    mlp.eps = eps
                    mlp.latent_norm = w["latent_norm_full"][rank * c_local : (rank + 1) * c_local]
                    mlp.latent_begin = torch.tensor([rank * c_local], dtype=torch.int32)
                    mlp.row_norm = None
                    mlp.dual_down_router = None
                    mlp.pipelined = False
                    mlp.concurrent_down = None
                    mlp.route_gather = None
                    mlp.prefill_route_gather = FakeRG()
                    mlp.router_projection = lambda x, _w=w: (x.float() @ _w["router_w"].float())
                    mlp.down = lambda x, _w=w: (x.float() @ _w["down_w"].float()).to(torch.bfloat16)
                    mlp.shared = _FakeShared(w["shared_w"])
                    mlp.router = route
                    expert_rows = []
                    mlp.expert_rows = expert_rows

                    def _run_experts(lat, ids, rw, _w=w, _rows=expert_rows):
                        _rows.append(lat.shape[0])
                        return (lat.float() @ _w["exp_w"].float() * (1.0 + 0.05 * rank)).to(torch.bfloat16)

                    mlp.experts = _run_experts
                    mlp.up = lambda x, _w=w: (x.float() @ _w["up_w_per_rank"][rank].float()).to(torch.bfloat16)
                    mlp.expert_reduce = lambda x: cluster_all_reduce(rank, x)
                    mlp.expert_rs = lambda x, dependencies=(): cluster_rs(rank, x)
                    mlp.expert_a2a = lambda x, dependencies=(): cluster_a2a(rank, x)
                    mlp.concurrent_expert_rs = FakeConcurrent(lambda x: cluster_rs(rank, x))
                    mlp.split_moe = bool(row_shard and split_moe)
                if row_shard:
                    n_sub = 2 * subchunks
                    rs_parts = tuple(FakeConcurrent(lambda x: cluster_rs(rank, x)) for _ in range(n_sub))
                    ag_parts = tuple(FakeConcurrent(lambda x: cluster_ag(rank, x)) for _ in range(n_sub))
                    dec.layers.append((w, attn, mlp, None, None, (rs_parts, ag_parts, rs_parts, ag_parts)))
                else:
                    dec.layers.append((w, attn, mlp, lambda x: cluster_all_reduce(rank, x), None, None))

            meta = SimpleNamespace(
                token_ids=torch.zeros(tokens, dtype=torch.int32),
                live_counts=torch.tensor([live, 1], dtype=torch.int32),
                starts=torch.zeros(1, dtype=torch.int32),
                lengths=torch.tensor([live], dtype=torch.int32),
                query_start_loc=torch.tensor([0, live], dtype=torch.int32),
                state_rows=torch.zeros(1, dtype=torch.int32),
                sample_indices=sample_indices,
            )
            results[rank] = dec(meta)
            expected_routes = [(h, h), (h, h - padding)] if row_shard and split_moe else [(tokens, live)]
            assert router_calls == expected_routes * (len(layer_kinds) - 1)
            expected_rows = [h, h] if (row_shard and split_moe) else [tokens]
            for _, _, mlp_obj, _, _, _ in dec.layers:
                if isinstance(mlp_obj, PreparedLatentMoE):
                    assert mlp_obj.expert_rows == expected_rows

        threads = [threading.Thread(target=rank_fn, args=(r,)) for r in range(world)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for err in errors:
            if err is not None:
                raise err
        return results

    serial_res = run_cluster(row_shard=False)
    sharded_res = run_cluster(row_shard=True)

    for rank in range(world):
        s_sampled, s_logits, s_aux, _ = serial_res[rank]
        r_sampled, r_logits, r_aux, _ = sharded_res[rank]
        assert torch.equal(r_sampled, s_sampled), f"sampled hidden mismatch on rank {rank}"
        assert torch.equal(r_logits, s_logits), f"logits mismatch on rank {rank}"
        if aux_layers:
            assert torch.equal(r_aux, s_aux), f"auxiliary mismatch on rank {rank}"
        else:
            assert r_aux is None and s_aux is None


@pytest.mark.parametrize(
    "tokens,row_shard,channel_rows,expected_chunk,expected_step,expected_row_shard",
    [
        # TP16 row-sharded prefill with 2048-row island channel (2 * REDUCE_ROWS):
        # 512 stays serial; 1024/1536/2048..4096 all split into two row-sharded halves.
        (512, True, 2048, None, None, False),
        (1024, True, 2048, 512, 512, True),
        (1536, True, 2048, 768, 768, True),
        (2048, True, 2048, 1024, 1024, True),
        (2560, True, 2048, 1280, 1280, True),
        (3072, True, 2048, 1536, 1536, True),
        (3584, True, 2048, 1792, 1792, True),
        (4096, True, 2048, 2048, 2048, True),
        # Smaller 1024-row channel (e.g. --prefill-chunk-size 1024 or 2-subchunk halves):
        (1024, True, 1024, 512, 512, True),
        (2048, True, 1024, 1024, 1024, True),
        (4096, True, 1024, 2048, 1024, True),
        # Non-row-sharded prefill preserves its 2048-token threshold and subchunking:
        (1024, False, 1024, None, None, False),
        (1536, False, 1024, None, None, False),
        (2048, False, 1024, 1024, 1024, False),
        (4096, False, 1024, 2048, 1024, False),
    ],
)
def test_prepared_decoder_selects_row_shard_pipeline_for_1024_through_4096(
    monkeypatch,
    tokens,
    row_shard,
    channel_rows,
    expected_chunk,
    expected_step,
    expected_row_shard,
):
    """PreparedDecoder starts step selection at half so 2048 fits, and enables 1024/1536 row-sharding."""
    world = 16
    hidden = 7168
    latent = 3584

    class _StubOp:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, *args, **kwargs):
            return self

    class _StubRuntime:
        world_size = world

        def should_allreduce(self, tensor):
            return tensor.shape[0] <= channel_rows

    monkeypatch.setattr(kimi_decoder, "PreparedShardedEmbedding", _StubOp)
    monkeypatch.setattr(kimi_decoder, "PreparedVocabularyProjection", _StubOp)
    monkeypatch.setattr(kimi_decoder, "PreparedGatherShards", type("_GS", (_StubOp,), {"fits": staticmethod(lambda *a: True)}))
    monkeypatch.setattr(kimi_decoder, "PreparedReduceScatter", type("_RS", (_StubOp,), {"fits": staticmethod(lambda *a: True)}))
    monkeypatch.setattr(kimi_decoder, "PreparedRowToColAllToAll", type("_A2A", (_StubOp,), {"fits": staticmethod(lambda *a: True)}))
    monkeypatch.setattr(kimi_decoder, "row_shard_surfaces", lambda rt: True)
    monkeypatch.setattr(kimi_decoder, "_route_max_rows", lambda rt, cfg, w: channel_rows)
    monkeypatch.setattr(kimi_decoder, "persistent_copy", lambda t: t)

    rt = _StubRuntime()
    source = torch.empty((tokens, hidden), dtype=torch.bfloat16)
    scratch = SimpleNamespace(
        activations=source,
        hidden=torch.empty((1, hidden), dtype=torch.bfloat16),
        local_logits=torch.empty((1, 16), dtype=torch.bfloat16),
        logits=torch.empty((1, 256), dtype=torch.bfloat16),
    )
    weights = SimpleNamespace(
        config=SimpleNamespace(
            text={
                "attn_res_block_size": 8,
                "rms_norm_eps": 1e-6,
                "routed_expert_hidden_size": latent,
                "vocab_size": 256,
            },
            layers=(),
            draft=None,
            mla_norm_eps=1e-6,
        ),
        embedding=torch.empty((256, hidden // world), dtype=torch.bfloat16),
        head=torch.empty((256 // world, hidden), dtype=torch.bfloat16),
        layers=(),
        draft=None,
        shard=SimpleNamespace(rank=0, world_size=world),
    )
    metadata = SimpleNamespace(
        starts=torch.zeros(1, dtype=torch.int32),
        token_ids=torch.zeros(tokens, dtype=torch.int32),
        live_counts=torch.tensor([tokens, 1], dtype=torch.int32),
        sample_indices=torch.tensor([tokens - 1], dtype=torch.int64),
    )
    buffers = SimpleNamespace(row_tuning=None)
    workspace = SimpleNamespace(overlap=True)

    dec = PreparedDecoder(
        weights,
        scratch,
        metadata,
        pool=None,
        mode="prefill",
        runtime=rt,
        vocabulary_runtime=None,
        embedding_runtime=None,
        router_runtime=None,
        vision_state=None,
        coordinator=None,
        session=None,
        name=f"prefill{tokens}",
        workspace=workspace,
        buffers=buffers,
        prefill_route_runtime=rt,
        row_shard_prefill=row_shard,
    )
    assert dec.pipeline_chunk == expected_chunk
    assert dec.reduce_step == expected_step
    assert dec.row_shard_prefill is expected_row_shard
    assert dec.split_kda is expected_row_shard
    if expected_row_shard:
        assert dec.shard_rows is not None and len(dec.shard_rows) == 2
        assert dec.shard_rows[0].numel() == expected_chunk // world
        assert dec.final_gather is not None
    else:
        assert dec.shard_rows is None
        assert dec.final_gather is None


@pytest.mark.parametrize("sources,write", [(0, -1), (0, 0), (3, -1), (3, 3)])
def test_aux_residual_mix_compiled_graph_matches_residual_stream_bit_exact(sources, write):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    from ignition.preparation.compilation import compile_forward

    device = torch.device("cuda:0")
    aux = torch.cuda.Stream(device=device)
    rows, hidden, blocks_n = 128, 7168, 8
    half = rows // 2
    g = torch.Generator(device=device).manual_seed(91 + write + sources)
    prefix_orig = torch.randn((rows, hidden), dtype=torch.bfloat16, device=device, generator=g)
    blocks_orig = torch.randn((rows, blocks_n, hidden), dtype=torch.bfloat16, device=device, generator=g)
    delta = torch.randn((half, hidden), dtype=torch.bfloat16, device=device, generator=g)
    score = torch.randn((hidden,), dtype=torch.float32, device=device, generator=g)
    norm = torch.randn((hidden,), dtype=torch.bfloat16, device=device, generator=g)

    prefix_ref = prefix_orig.clone()
    blocks_ref = blocks_orig.clone()
    out_ref = torch.empty((half, hidden), dtype=torch.bfloat16, device=device)
    kimi_residual.ResidualStream(prefix_ref[half:], blocks_ref[half:], out_ref).mix(
        delta, kimi_residual.ADD, sources=sources, write=write,
        score=score, norm=norm, eps=1e-6, output_eps=1e-6,
    )

    prefix_cand = prefix_orig.clone()
    blocks_cand = blocks_orig.clone()

    class _AuxMixStep:
        def __init__(self):
            self.saved = torch.empty((half, hidden), dtype=torch.bfloat16, device=device)
            self.ws = torch.empty(0, dtype=torch.uint8, device=device)

        def __call__(self):
            out = torch.empty((half, hidden), dtype=torch.bfloat16, device=device)
            kimi_decoder._aux_residual_mix(
                prefix_cand[half:], delta, blocks_cand[half:], score, norm, out,
                1e-6, 1e-6, sources, write, kimi_residual.ADD, aux.cuda_stream,
            )
            kimi_decoder._join_shared_expert(prefix_cand, out, [out], self.ws, aux.cuda_stream)
            self.saved.copy_(out)

    step = _AuxMixStep()
    compiled = compile_forward(step)
    # compile_forward executes one warmup call on caller-owned state; restore before checking.
    prefix_cand.copy_(prefix_orig)
    blocks_cand.copy_(blocks_orig)
    step.saved.fill_(float("nan"))
    torch.cuda.synchronize(device)
    compiled()
    torch.cuda.synchronize(device)
    assert torch.equal(step.saved, out_ref)
    assert torch.equal(prefix_cand, prefix_ref)
    assert torch.equal(blocks_cand, blocks_ref)

    # Verify CUDA graph capture + replay with changed delta and zero replay allocations.
    prefix_ref2 = prefix_orig.clone()
    blocks_ref2 = blocks_orig.clone()
    delta2 = torch.randn((half, hidden), dtype=torch.bfloat16, device=device, generator=g)
    out_ref2 = torch.empty((half, hidden), dtype=torch.bfloat16, device=device)
    kimi_residual.ResidualStream(prefix_ref2[half:], blocks_ref2[half:], out_ref2).mix(
        delta2, kimi_residual.ADD, sources=sources, write=write,
        score=score, norm=norm, eps=1e-6, output_eps=1e-6,
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled()
    torch.cuda.synchronize(device)
    try:
        prefix_cand.copy_(prefix_orig)
        blocks_cand.copy_(blocks_orig)
        delta.copy_(delta2)
        step.saved.fill_(float("nan"))
        torch.cuda.synchronize(device)
        before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == before
        assert torch.equal(step.saved, out_ref2)
        assert torch.equal(prefix_cand, prefix_ref2)
        assert torch.equal(blocks_cand, blocks_ref2)
    finally:
        graph.reset()


def test_non_terminal_prefill_skips_final_layer_mlp_and_concurrent_shared_expert(monkeypatch):
    """Non-sampling prefill without scoring or aux capture skips the dead final-layer MLP.

    When sample=False on the last layer, the MLP output is unread, so Inductor DCE can prune
    the shared-expert join while keeping the auxiliary-stream fork alive and causing
    cudaErrorStreamCaptureUnjoined during graph capture.
    """
    tokens, hidden = 8, 64
    block_size = 4
    eps = 1e-6

    def _cpu_mix(self, update, mode, **kwargs):
        out = kwargs.get("output")
        return update if out is None else out.copy_(update)

    monkeypatch.setattr(kimi_residual.ResidualStream, "mix", _cpu_mix)

    dec = object.__new__(PreparedDecoder)
    dec.weights = SimpleNamespace(
        config=SimpleNamespace(
            text={"attn_res_block_size": block_size, "rms_norm_eps": eps},
            layers=("kda", "mla"),
        ),
        shard=SimpleNamespace(rank=0, world_size=1),
        output_res_score=torch.zeros(hidden, dtype=torch.float32),
        norm=torch.ones(hidden, dtype=torch.bfloat16),
    )
    dec.mode = "prefill"
    dec.sample = False
    dec.vision_state = None
    dec.tokens = tokens
    dec.hidden = hidden
    dec.sequences = 1
    dec.verification_columns = 1
    dec.shared_index_type = None
    dec.index_shards = None
    dec.replay = None
    dec.scoring = None
    dec.compact_head = False
    dec.row_mixes = None
    dec.residual_blocks = 1
    dec.auxiliary_layers = ()
    dec.auxiliary_stream = None
    dec.steering_state = None
    dec.embedding = SimpleNamespace(
        lookup=lambda ids, num_rows: torch.randn((tokens, hidden), dtype=torch.bfloat16),
        gather=lambda local: local,
    )
    dec.head = lambda x: x
    dec.pipeline_chunk = None
    dec.reduce_step = None
    dec.subchunks = 0
    dec.row_shard_prefill = False
    dec.split_kda = False
    dec.shard_rows = None
    dec.final_gather = None

    attn_calls = []
    mlp_calls = []
    reduce_calls = []

    def make_layer(layer_idx: int):
        w = {
            "attention_res_score": torch.zeros(hidden, dtype=torch.float32),
            "input_layernorm": torch.ones(hidden, dtype=torch.bfloat16),
            "mlp_res_score": torch.zeros(hidden, dtype=torch.float32),
            "post_attention_layernorm": torch.ones(hidden, dtype=torch.bfloat16),
        }

        def _attn(x, _meta, **kwargs):
            attn_calls.append(layer_idx)
            return x * 0.5

        def _mlp(x, **kwargs):
            mlp_calls.append(layer_idx)
            return x * 0.25

        def _reduce(x):
            reduce_calls.append(layer_idx)
            return x

        return (w, _attn, _mlp, _reduce, None, None)

    dec.layers = [make_layer(0), make_layer(1)]
    meta = SimpleNamespace(
        token_ids=torch.zeros(tokens, dtype=torch.int32),
        live_counts=torch.tensor([tokens, 1], dtype=torch.int32),
        starts=torch.zeros(1, dtype=torch.int32),
        lengths=torch.tensor([tokens], dtype=torch.int32),
        query_start_loc=torch.tensor([0, tokens], dtype=torch.int32),
        state_rows=torch.zeros(1, dtype=torch.int32),
        sample_indices=torch.tensor([tokens - 1], dtype=torch.int64),
    )
    sampled, logits, aux, scoring_out = dec(meta)
    assert sampled is None and logits is None and aux is None
    assert scoring_out is None or (isinstance(scoring_out, tuple) and scoring_out[0] is None)
    # Both layers run attention (writing KV/KDA caches), but only layer 0 runs reduce + MLP.
    assert attn_calls == [0, 1]
    assert mlp_calls == [0]
    assert reduce_calls == [0, 0]


@torch.library.custom_op("flare::test_split_dsa_attend", mutates_args=("out",))
def _test_split_dsa_attend(
    absorbed: torch.Tensor, selected: torch.Tensor, history: torch.Tensor, out: torch.Tensor
) -> None:
    pass


@_test_split_dsa_attend.register_fake
def _fake_test_split_dsa_attend(absorbed, selected, history, out):
    pass


@torch.library.custom_op("flare::test_split_dsa_finish", mutates_args=("out",))
def _test_split_dsa_finish(core: torch.Tensor, gate: torch.Tensor, out: torch.Tensor) -> None:
    pass


@_test_split_dsa_finish.register_fake
def _fake_test_split_dsa_finish(core, gate, out):
    pass


def test_split_dsa_p_att_rs_0_anchors_consumed_dsa_state_with_zero_snapshot(monkeypatch):
    """Split-DSA p_att_rs_0 anchors (absorbed, selected_all, history) so attend_chunk(h, 2h) stays ordered."""
    from collections import deque
    from torch.fx.experimental.proxy_tensor import make_fx
    from hyperflare_recipes.components import collectives
    from hyperflare_recipes.recipes.kimi3.attention import MLAProjectionOutput
    from ignition.preparation.compilation import _lower_storage

    def _storage_root(node):
        seen = set()
        cur = node
        while isinstance(cur, torch.fx.Node) and cur not in seen:
            seen.add(cur)
            if cur.op == "call_function" and isinstance(cur.target, torch._ops.OpOverload):
                schema = cur.target._schema
                if len(schema.returns) == 1 and schema.returns[0].alias_info is not None:
                    aliases = schema.returns[0].alias_info.before_set
                    nxt = None
                    for idx, arg_spec in enumerate(schema.arguments):
                        if arg_spec.alias_info is not None and aliases & arg_spec.alias_info.before_set:
                            val = cur.args[idx] if idx < len(cur.args) else cur.kwargs.get(arg_spec.name)
                            if isinstance(val, torch.fx.Node):
                                nxt = val
                                break
                    if nxt is not None:
                        cur = nxt
                        continue
            break
        return cur

    def _trace_dag(fn):
        mod = make_fx(fn, tracing_mode="fake", _allow_non_fake_inputs=True, _disable_torch_fn_metadata_mode=True)()
        calls = _lower_storage(mod)
        lowered_ops = [
            n.target._schema.name
            for n in mod.graph.nodes
            if n.op == "call_function" and isinstance(n.target, torch._ops.OpOverload)
        ]
        call_names = [
            inv.target._schema.name if isinstance(inv.target, torch._ops.OpOverload) else str(inv.target)
            for inv in calls
        ]
        storage_nodes = []
        transitive = {}
        for n in mod.graph.nodes:
            if n.op == "call_function" and n.target is torch.ops.flare.storage_call.default:
                reads = set()
                for x in n.args[0]:
                    if isinstance(x, torch.fx.Node):
                        reads.add(_storage_root(x))
                        reads.update(transitive.get(x, ()))
                writes = {_storage_root(x) for x in n.args[1] if isinstance(x, torch.fx.Node)}
                storage_nodes.append((int(n.args[2]), reads, writes))
            else:
                root = _storage_root(n)
                acc = {root} if root is not n else set()
                for arg in n.all_input_nodes:
                    acc.add(_storage_root(arg))
                    acc.update(transitive.get(arg, ()))
                if acc:
                    transitive[n] = acc
        adj = {i: set() for i in range(len(calls))}
        last_writer = {}
        readers_since = {}
        for h, reads, writes in storage_nodes:
            for r in reads:
                if r in last_writer and last_writer[r] != h:
                    adj[last_writer[r]].add(h)
                readers_since.setdefault(r, set()).add(h)
            for w in writes:
                if w in last_writer and last_writer[w] != h:
                    adj[last_writer[w]].add(h)
                for rd in readers_since.get(w, ()):
                    if rd != h:
                        adj[rd].add(h)
                last_writer[w] = h
                readers_since[w] = set()
        return lowered_ops, call_names, adj

    def _has_path(adj, src, dst):
        q = deque([src])
        seen = {src}
        while q:
            u = q.popleft()
            if u == dst:
                return True
            for v in adj.get(u, ()):
                if v not in seen:
                    seen.add(v)
                    q.append(v)
        return False

    monkeypatch.setattr(kimi_residual.ResidualStream, "mix", lambda self, delta, mode, **kw: (self.output if kw.get("output") is None else kw["output"]))
    tokens, h, hidden, world = 8, 4, 16, 2
    sub_st = h // world
    absorbed_buf = torch.zeros((tokens, 2, 8), dtype=torch.bfloat16)
    gate_buf = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
    selected_buf = torch.zeros((tokens, 4), dtype=torch.int32)
    history_buf = torch.zeros((8, 8), dtype=torch.float8_e4m3fn)
    recorded_anchors = []

    class _FakeSplitDSA:
        def supports_split_core(self, half_rows: int) -> bool:
            return half_rows == h

        def project_input_chunk(self, x):
            return x

        def prepare_core(self, hidden_full, projected, meta):
            proj = MLAProjectionOutput(
                absorbed=absorbed_buf, rope=None, latent=hidden_full, query_norm=hidden_full, gate=gate_buf
            )
            return proj, selected_buf, history_buf

        def attend_chunk(self, start, end, dsa_state, meta):
            out = torch.empty((end - start, hidden), dtype=torch.bfloat16)
            _test_split_dsa_attend(dsa_state[0].absorbed[start:end], dsa_state[1][start:end], dsa_state[2], out)
            return out

        def finish_chunk(self, core, gate):
            out = torch.empty_like(core)
            _test_split_dsa_finish(core, gate, out)
            return out

    def _make_rs(handle):
        rs = object.__new__(collectives.ConcurrentReduceScatter)
        rs.reduce = SimpleNamespace(
            output=None,
            output_layout=((sub_st, hidden), (hidden, 1), torch.bfloat16),
            concurrent_input=None,
            handle=handle,
        )
        rs.stream_handle = 700 + handle

        orig_start = collectives.ConcurrentReduceScatter.start

        def _tracking_start(self_rs, source, output=None, *, dependencies=(), clone=True, anchors=()):
            if handle == 101:
                recorded_anchors.append(anchors)
            return orig_start(self_rs, source, output=output, dependencies=dependencies, clone=clone, anchors=anchors)

        rs.start = _tracking_start.__get__(rs, collectives.ConcurrentReduceScatter)
        return rs

    def _make_ag(handle):
        ag = object.__new__(collectives.ConcurrentGatherShards)
        ag.gather = SimpleNamespace(
            output=None,
            output_layout=((h, hidden), (hidden, 1), torch.bfloat16),
            concurrent_input=None,
            handle=handle,
        )
        ag.stream_handle = 800 + handle
        return ag

    class _FakeSyncRS:
        def __call__(self, x, *, dependencies=()):
            return x[:sub_st]

    class _FakeSyncAG:
        def __call__(self, x, *, dependencies=()):
            return x.repeat(world, 1)

    class _FakeDenseMLP(PreparedMLP):
        def __init__(self):
            pass

        def __call__(self, x):
            return x

    dec = object.__new__(PreparedDecoder)
    dec.weights = SimpleNamespace(
        config=SimpleNamespace(text={"attn_res_block_size": 4, "rms_norm_eps": 1e-6}, layers=("dsa",)),
        shard=SimpleNamespace(rank=0, world_size=world),
        output_res_score=torch.zeros(hidden, dtype=torch.float32),
        norm=torch.ones(hidden, dtype=torch.bfloat16),
    )
    dec.mode = "prefill"
    dec.sample = True
    dec.vision_state = None
    dec.tokens = tokens
    dec.hidden = hidden
    dec.sequences = 1
    dec.verification_columns = 1
    dec.shared_index_type = None
    dec.index_shards = None
    dec.replay = None
    dec.scoring = None
    dec.compact_head = False
    dec.row_mixes = None
    dec.residual_blocks = 1
    dec.auxiliary_layers = ()
    dec.auxiliary_stream = None
    dec.steering_state = None
    dec.embedding = SimpleNamespace(
        lookup=lambda ids, num_rows: torch.zeros((tokens, hidden), dtype=torch.bfloat16),
        gather=lambda local: local,
    )
    dec.head = lambda x: x
    dec.pipeline_chunk = h
    dec.reduce_step = h
    dec.subchunks = 1
    dec.row_shard_prefill = True
    dec.split_kda = False
    dec.shard_rows = (torch.arange(0, sub_st), torch.arange(h, h + sub_st))
    dec.final_gather = lambda sub, dependencies=(): sub.repeat(world, 1)

    w = {
        "attention_res_score": torch.zeros(hidden, dtype=torch.float32),
        "input_layernorm": torch.ones(hidden, dtype=torch.bfloat16),
        "mlp_res_score": torch.zeros(hidden, dtype=torch.float32),
        "post_attention_layernorm": torch.ones(hidden, dtype=torch.bfloat16),
    }
    crs = (_make_rs(101), _make_rs(102))
    cag = (_make_ag(201), _make_ag(202))
    rs_parts = (_FakeSyncRS(), _FakeSyncRS())
    ag_parts = (_FakeSyncAG(), _FakeSyncAG())
    dec.layers = [(w, _FakeSplitDSA(), _FakeDenseMLP(), None, None, (rs_parts, ag_parts, crs, cag, crs, cag))]

    meta = SimpleNamespace(
        token_ids=torch.zeros(tokens, dtype=torch.int32),
        live_counts=torch.tensor([tokens, 1], dtype=torch.int32),
        starts=torch.zeros(1, dtype=torch.int32),
        lengths=torch.tensor([tokens], dtype=torch.int32),
        query_start_loc=torch.tensor([0, tokens], dtype=torch.int32),
        state_rows=torch.zeros(1, dtype=torch.int32),
        sample_indices=torch.tensor([tokens - 1], dtype=torch.int64),
    )

    def _run_decoder():
        sampled, logits, _, _ = dec(meta)
        return sampled.sum() + logits.sum()

    lowered_ops, names, adj = _trace_dag(_run_decoder)
    assert "flare::snapshot" not in lowered_ops
    assert len(recorded_anchors) >= 1
    assert recorded_anchors[0] == (absorbed_buf, selected_buf, history_buf)
    attends = [i for i, n in enumerate(names) if n == "flare::test_split_dsa_attend"]
    starts = [i for i, n in enumerate(names) if n == "flare::start_reduce_scatter"]
    joins = [i for i, n in enumerate(names) if n == "flare::join_reduce_scatter"]
    assert len(attends) == 2 and len(starts) >= 1 and len(joins) >= 1
    assert _has_path(adj, attends[0], starts[0])
    assert _has_path(adj, starts[0], attends[1])
    assert _has_path(adj, attends[1], joins[0])

    # Negative control: anchoring the dead core_0 tensor fails to order start_reduce_scatter before attend_chunk(1).
    def _dead_anchor_forward():
        core_0 = torch.empty((h, hidden), dtype=torch.bfloat16)
        _test_split_dsa_attend(absorbed_buf[:h], selected_buf[:h], history_buf, core_0)
        att_out_0 = torch.empty((h, hidden), dtype=torch.bfloat16)
        _test_split_dsa_finish(core_0, gate_buf[:h], att_out_0)
        p = _make_rs(103).start(att_out_0, clone=False, anchors=(core_0,))
        core_1 = torch.empty((h, hidden), dtype=torch.bfloat16)
        _test_split_dsa_attend(absorbed_buf[h:], selected_buf[h:], history_buf, core_1)
        att_out_1 = torch.empty((h, hidden), dtype=torch.bfloat16)
        _test_split_dsa_finish(core_1, gate_buf[h:], att_out_1)
        out_0 = _make_rs(103).finish(p, att_out_1)
        return out_0.sum() + att_out_1.sum()

    _, neg_names, neg_adj = _trace_dag(_dead_anchor_forward)
    neg_attends = [i for i, n in enumerate(neg_names) if n == "flare::test_split_dsa_attend"]
    neg_start = neg_names.index("flare::start_reduce_scatter")
    assert not _has_path(neg_adj, neg_start, neg_attends[1])


@pytest.mark.parametrize("tokens,channel_rows,expect_alias_crs_sm", [
    (1024, 1024, True),   # reduce_step=512 -> use_ws_rs=True: crs_sm aliases crs, no .cag. plans
    (512, 256, False),    # not row-sharded (tokens < 1024) -> skip; tested below via patched half
])
def test_island_row_shard_drops_unused_cag_and_aliases_ws_ro_crs_sm(
    monkeypatch, tokens, channel_rows, expect_alias_crs_sm
):
    """Island row-sharded layers omit unused .cag. plans and alias crs_sm=crs at reduce_step>=512."""
    from hyperflare_recipes.components import collectives

    world = 16
    hidden = 7168
    latent = 3584
    if tokens == 512:
        # Exercise reduce_step=256 (<512) with 1024 tokens and channel_rows=256.
        tokens = 1024

    rs_calls = []
    ag_calls = []

    class _StubOp:
        def __init__(self, *args, **kwargs):
            self.name = kwargs.get("name", "")
            self.transport = kwargs.get("transport")
            self.concurrent = kwargs.get("concurrent", False)
            self.plan = object()
            self.runtime = kwargs.get("runtime")

        def functional(self, *args, **kwargs):
            return self

        def input_plans(self):
            return ()

        def output_plans(self):
            return ()

    class _StubMLP(_StubOp):
        all_plans = ()

    class _StubRS(_StubOp):
        fits = staticmethod(lambda *a: True)

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            rs_calls.append((self.name, self.concurrent, self.transport))

    class _StubAG(_StubOp):
        fits = staticmethod(lambda *a: True)

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            ag_calls.append((self.name, self.concurrent, self.transport))

    class _StubConcurrentRS:
        def __init__(self, op, **kwargs):
            self.reduce = op

        def functional(self, **kwargs):
            return self

    class _StubConcurrentAG:
        def __init__(self, op, **kwargs):
            self.gather = op

        def functional(self, **kwargs):
            return self

    class _StubRuntime:
        world_size = world
        island_rs = SimpleNamespace(blocks=16)

        def should_allreduce(self, tensor):
            return tensor.shape[0] <= channel_rows

    monkeypatch.setattr(kimi_decoder, "PreparedShardedEmbedding", _StubOp)
    monkeypatch.setattr(kimi_decoder, "PreparedVocabularyProjection", _StubOp)
    monkeypatch.setattr(kimi_decoder, "PreparedReduceScatter", _StubRS)
    monkeypatch.setattr(kimi_decoder, "PreparedGatherShards", _StubAG)
    monkeypatch.setattr(kimi_decoder, "ConcurrentReduceScatter", _StubConcurrentRS)
    monkeypatch.setattr(kimi_decoder, "ConcurrentGatherShards", _StubConcurrentAG)
    monkeypatch.setattr(kimi_decoder, "PreparedRowToColAllToAll", type("_A2A", (_StubOp,), {"fits": staticmethod(lambda *a: True)}))
    monkeypatch.setattr(kimi_decoder, "PreparedKDA", _StubOp)
    monkeypatch.setattr(kimi_decoder, "PreparedMLP", _StubMLP)
    monkeypatch.setattr(kimi_decoder, "row_shard_surfaces", lambda rt: True)
    monkeypatch.setattr(kimi_decoder, "_route_max_rows", lambda rt, cfg, w: channel_rows)
    monkeypatch.setattr(kimi_decoder, "persistent_copy", lambda t: t)
    monkeypatch.setattr(collectives, "_island_row_shard", lambda rt: getattr(rt, "island_rs", None) is not None)

    rt = _StubRuntime()
    source = torch.empty((tokens, hidden), dtype=torch.bfloat16)
    scratch = SimpleNamespace(
        activations=source,
        hidden=torch.empty((1, hidden), dtype=torch.bfloat16),
        local_logits=torch.empty((1, 16), dtype=torch.bfloat16),
        logits=torch.empty((1, 256), dtype=torch.bfloat16),
    )
    layer_w = {
        "attention": {},
        "mlp": {},
        "attention_res_score": torch.zeros(hidden, dtype=torch.float32),
        "mlp_res_score": torch.zeros(hidden, dtype=torch.float32),
        "input_layernorm": torch.ones(hidden, dtype=torch.bfloat16),
        "post_attention_layernorm": torch.ones(hidden, dtype=torch.bfloat16),
    }
    weights = SimpleNamespace(
        config=SimpleNamespace(
            text={
                "attn_res_block_size": 8,
                "rms_norm_eps": 1e-6,
                "routed_expert_hidden_size": latent,
                "vocab_size": 256,
            },
            layers=("kda",),
            draft=None,
            mla_norm_eps=1e-6,
        ),
        embedding=torch.empty((256, hidden // world), dtype=torch.bfloat16),
        head=torch.empty((256 // world, hidden), dtype=torch.bfloat16),
        layers=(layer_w,),
        draft=None,
        shard=SimpleNamespace(rank=0, world_size=world),
    )
    metadata = SimpleNamespace(
        starts=torch.zeros(1, dtype=torch.int32),
        token_ids=torch.zeros(tokens, dtype=torch.int32),
        live_counts=torch.tensor([tokens, 1], dtype=torch.int32),
        sample_indices=torch.tensor([tokens - 1], dtype=torch.int64),
    )
    pool = SimpleNamespace(kda_layer=lambda idx: None, recurrent=lambda idx: None)
    buffers = SimpleNamespace(row_tuning=None)
    workspace = SimpleNamespace(overlap=True, register_parallel=lambda *a, **kw: None)

    dec = PreparedDecoder(
        weights,
        scratch,
        metadata,
        pool=pool,
        mode="prefill",
        runtime=rt,
        vocabulary_runtime=None,
        embedding_runtime=None,
        router_runtime=None,
        vision_state=None,
        coordinator=None,
        session=None,
        name="prefill_island",
        workspace=workspace,
        buffers=buffers,
        prefill_route_runtime=rt,
        row_shard_prefill=True,
    )
    _, _, _, _, _, row_shard_ops = dec.layers[0]
    _, _, crs, cag, crs_sm, cag_sm = row_shard_ops
    assert not any(".cag." in name for name, _, _ in ag_calls)
    assert cag is cag_sm
    if expect_alias_crs_sm:
        assert crs_sm is crs
        assert not any(".crs_sm." in name for name, _, _ in rs_calls)
        assert all(tr == "ws_ro" for name, conc, tr in ag_calls if conc)
    else:
        assert crs_sm is not crs
        assert any(".crs_sm." in name and tr == "sm_local" for name, _, tr in rs_calls)
        assert all(tr == "sm_local" for name, conc, tr in ag_calls if conc)


def test_kimi3_model_weights_load_threads_group_and_fails_closed_for_bf12_tp(monkeypatch):
    """ModelWeights.load threads group for BF12+CSR TP alignment and fails closed when group is missing."""
    from hyperflare_recipes.components import bf12_csr
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.kimi3 import weights as kimi_weights

    pack_calls = []

    class _FakeLoader:
        def __init__(self, manifest, device, *, shard, **kwargs):
            self.device = device
            self.shard = shard
            self.scale_scratch = None
            self.config = SimpleNamespace(hidden=128, vocabulary=256, layers=(), text={}, dsa=None)
            self._sources = {
                "language_model.lm_head.weight": SimpleNamespace(dtype=torch.bfloat16, ndim=2, shape=(256, 128))
            }

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def linear(self, prefix, **kwargs):
            return torch.empty((16, 64), dtype=torch.bfloat16)

        def load_tensor(self, name, **kwargs):
            return torch.empty((128, 128), dtype=torch.bfloat16)

        def score(self, *args):
            return torch.empty((128,), dtype=torch.float32)

    monkeypatch.setattr(kimi_weights, "KimiWeightLoader", _FakeLoader)
    monkeypatch.setattr(kimi_weights, "allocated_tensor_bytes", lambda dev: 0)
    monkeypatch.setattr(kimi_weights, "release_unused", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(bf12_csr, "bf12_csr_supported", lambda dev, **kw: True)
    monkeypatch.setattr(
        bf12_csr,
        "pack_bf12_csr_head",
        lambda raw, *, group=None, unify_exp_lut=False: (
            pack_calls.append((group, unify_exp_lut)) or SimpleNamespace(packed=True)
        ),
    )

    shard_tp2 = TensorParallelShard(0, 2)
    fake_group = object()

    # With peers=None and explicit group=fake_group, TP alignment receives fake_group.
    loaded = kimi_weights.ModelWeights.load(
        SimpleNamespace(),
        torch.device("cuda:0"),
        shard=shard_tp2,
        peers=None,
        group=fake_group,
        vision=False,
    )
    assert loaded.head.packed is True
    assert pack_calls == [(fake_group, True)]

    # With peers=None and group=None on world_size > 1, ModelWeights.load fails closed.
    with pytest.raises(ValueError, match="explicit process group"):
        kimi_weights.ModelWeights.load(
            SimpleNamespace(),
            torch.device("cuda:0"),
            shard=shard_tp2,
            peers=None,
            group=None,
            vision=False,
        )

