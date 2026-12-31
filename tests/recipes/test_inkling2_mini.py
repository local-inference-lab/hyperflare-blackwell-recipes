# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Mini checkpoint geometry, independent loop histories, and expert replay."""

from dataclasses import fields
import json
import os
from pathlib import Path

import pytest
import torch

from hyperflare_recipes.recipes.inkling2.config import ModelConfig


class ExpertForward:
    def __init__(self, operation, source, ids, routes):
        self.operation, self.source, self.ids, self.routes = operation, source, ids, routes
        self.output = torch.empty_like(source)

    def __call__(self):
        self.output.copy_(self.operation(self.source, self.ids, self.routes))


_FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def mini_config_dir(tmp_path):
    (tmp_path / "config.json").write_text((_FIXTURES / "inkling2_mini_config.json").read_text())
    (tmp_path / "hf_quant_config.json").write_text((_FIXTURES / "inkling2_mini_quant_config.json").read_text())
    return tmp_path


@pytest.fixture
def snapshot():
    path = os.environ.get("FLARE_INKLING2_MINI_SNAPSHOT")
    if path is None:
        pytest.skip("requires FLARE_INKLING2_MINI_SNAPSHOT")
    return Path(path)


def test_mini_visits_and_cache_storage(mini_config_dir):
    from hyperflare_recipes.recipes.inkling2.pool import continuation_layout, RankGeometry, page_specs
    config = ModelConfig.load(mini_config_dir)
    t = config.text
    assert len(t.visits) == 48
    assert t.visits[6:18] == tuple((i, 0) for i in range(6, 18))
    assert t.visits[18:30] == tuple((i, 1) for i in range(6, 18))
    assert t.visits[30:42] == tuple((i, 2) for i in range(6, 18))
    assert t.visits[42:] == tuple((i, 0) for i in range(18, 24))
    cache = t.cache_config
    geometry = RankGeometry.of(cache, 1)
    layout = continuation_layout(cache, geometry)
    histories = [layout.region(f"layer{i}.attention_convolution") for i in (6, 18, 30)]
    assert len({r.offset for r in histories}) == 3
    assert cache.global_layers == (5, 11, 17, 23, 29, 35, 41, 47)
    assert sum(s[0] for _, s in page_specs(cache, geometry)) == 2097152
    assert config.draft.taps == (5, 23, 41, 48)
    draft_layout = continuation_layout(cache, geometry, config.draft)
    assert draft_layout.row_bytes == 102_891_520
    assert sum(s[0] for _, s in page_specs(cache, geometry, config.draft)) == 2_359_296
    for layer in sorted(config.draft.local_layers):
        for kind in ("key", "value"):
            region = draft_layout.region(f"draft{layer}.{kind}")
            assert region.shape == (config.draft.window, geometry.kv_heads, geometry.head_dim)
            assert region.dtype == torch.float8_e4m3fn


def test_public_release_configuration(mini_config_dir):
    raw = json.loads((mini_config_dir / "config.json").read_text())
    precision = json.loads((mini_config_dir / "hf_quant_config.json").read_text())
    raw.update(architectures=["Inkling2LoopForConditionalGeneration"], dtype="bfloat16",
               quantization_config=precision)
    raw["text_config"]["model_type"] = "inkling2_loop_text"
    raw["vision_config"].update(model_type="inkling2_vision", text_hidden_size=2304)
    for flag in ("pre_norm_pre_affine", "final_norm_pre_affine"):
        raw["text_config"].pop(flag, None)
    model = ModelConfig.from_dict(raw)
    assert model.text.hidden == 2304 and len(model.text.visits) == 48
    assert model.quantization == precision


def test_public_precision_summary_loads_layer_map(mini_config_dir, tmp_path):
    target = tmp_path / "summary"
    target.mkdir()
    raw = json.loads((mini_config_dir / "config.json").read_text())
    raw["quantization_config"] = dict(quant_method="modelopt", quant_algo="NVFP4")
    (target / "config.json").write_text(json.dumps(raw))
    precision = (mini_config_dir / "hf_quant_config.json").read_text()
    (target / "hf_quant_config.json").write_text(precision)
    assert ModelConfig.load(target).quantization == json.loads(precision)


def test_varloop_release_configuration(mini_config_dir):
    # Adapt the reduced local Mini fixture to match the public varloop checkpoint's schema differences
    # (no top-level dtype, explicit sub-config model_type/text_hidden_size, and loop_config.is_varloop=True).
    raw = json.loads((mini_config_dir / "config.json").read_text())
    precision = json.loads((mini_config_dir / "hf_quant_config.json").read_text())
    raw.pop("dtype", None)
    raw.update(architectures=["Inkling2LoopForConditionalGeneration"], quantization_config=precision)
    raw["text_config"]["model_type"] = "inkling2_loop_text"
    raw["text_config"]["loop_config"]["is_varloop"] = True
    raw["vision_config"].update(model_type="inkling2_vision", text_hidden_size=2304)
    for flag in ("pre_norm_pre_affine", "final_norm_pre_affine"):
        raw["text_config"].pop(flag, None)
    model = ModelConfig.from_dict(raw)
    assert model.text.hidden == 2304 and len(model.text.visits) == 48
    assert model.quantization == precision


def test_mini_preparation_identity(mini_config_dir):
    from hyperflare_recipes.recipes.inkling2.config import LoopConfig, MiniTextConfig

    mini = ModelConfig.load(mini_config_dir)
    assert type(mini.text) is MiniTextConfig
    assert type(mini.text.loop) is LoopConfig
    assert tuple(f.name for f in fields(LoopConfig)) == ("core_start", "core_end", "num_passes", "gate_rank")
    raw = json.loads((mini_config_dir / "config.json").read_text())
    raw["quantization_config"] = json.loads((mini_config_dir / "hf_quant_config.json").read_text())
    raw["text_config"]["loop_config"]["is_varloop"] = True
    varloop = ModelConfig.from_dict(raw)
    assert varloop.text == mini.text
    assert varloop.text.loop == mini.text.loop


@pytest.mark.parametrize("field,value", [("num_passes", 0), ("core_start", 7), ("core_end", 30), ("is_varloop", "true")])
def test_invalid_loop_geometry(mini_config_dir, field, value):
    raw = json.loads((mini_config_dir / "config.json").read_text())
    raw["quantization_config"] = json.loads((mini_config_dir / "hf_quant_config.json").read_text())
    raw["text_config"]["loop_config"][field] = value
    with pytest.raises(ValueError):
        ModelConfig.from_dict(raw)


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires assigned CUDA device")
@pytest.mark.parametrize("layer", [0, 20])
def test_expert_checkpoint_replay(snapshot, layer):
    from ignition import runtime_patches
    runtime_patches.apply()
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.components.situ_experts import PreparedSiTUExperts
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from hyperflare_recipes.recipes.inkling2.mini_weights import MiniWeightLoader
    from hyperflare_recipes.recipes.inkling2.mini_experts import load_experts
    with MiniWeightLoader(inspect_indexed_checkpoint(snapshot), "cuda:0", shard=TensorParallelShard(0, 1), vision=False) as loader:
        experts = load_experts(loader, layer, shard=loader.shard)
    operation = PreparedSiTUExperts(experts, tokens=4, top_k=8)
    torch.manual_seed(917)
    x = torch.randn(4, 2304, device="cuda", dtype=torch.bfloat16)
    ids = torch.arange(32, device="cuda", dtype=torch.int32).reshape(4, 8)
    ids[-1] = -1
    weights = torch.softmax(torch.randn(4, 8, device="cuda"), -1) * 8
    expected = operation(x, ids, weights)
    assert torch.isfinite(expected).all()
    assert torch.count_nonzero(expected[-1]) == 0
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = operation(x, ids, weights)
    for _ in range(3):
        x.normal_()
        expected = operation(x, ids, weights)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires assigned CUDA device")
@pytest.mark.parametrize("layer", [0, 20])
def test_expert_vllm_agreement(snapshot, layer):
    reference = os.environ.get("FLARE_INKLING2_MINI_REFERENCE")
    if not reference:
        pytest.skip("requires independently generated vLLM expert fixtures")
    from safetensors.torch import load_file
    from ignition import runtime_patches
    runtime_patches.apply()
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.components.situ_experts import PreparedSiTUExperts
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from hyperflare_recipes.recipes.inkling2.mini_weights import MiniWeightLoader
    from hyperflare_recipes.recipes.inkling2.mini_experts import load_experts
    tensors = load_file(reference, device="cuda")
    with MiniWeightLoader(inspect_indexed_checkpoint(snapshot), "cuda:0", shard=TensorParallelShard(0, 1), vision=False) as loader:
        experts = load_experts(loader, layer, shard=loader.shard)
    for tokens in (1, 4, 8, 32, 128, 4096, 8192):
        prefix = f"layer{layer}.{tokens}."
        operation = PreparedSiTUExperts(experts, tokens=tokens, top_k=8)
        actual = operation(tensors[prefix + "input"], tensors[prefix + "ids"].int(), tensors[prefix + "routes"])
        expected = tensors[prefix + "output"]
        error = (actual.float() - expected.float()).norm() / expected.float().norm()
        print(f"layer={layer} tokens={tokens} relative_l2={error.item():.6g}")
        # GB10 fixtures measure at most 3.93e-7; allow FP32 reduction-order variation.
        assert torch.isfinite(actual).all() and error <= 1e-6


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires assigned CUDA device")
@pytest.mark.parametrize("layer", [0, 20])
@torch.no_grad()
def test_expert_compiled_catalog_restore(snapshot, tmp_path, layer):
    from ignition import runtime_patches
    runtime_patches.apply()
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.components.situ_experts import PreparedSiTUExperts
    from ignition.preparation.aot import ForwardCache
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from ignition.preparation.execution import GraphSignature
    from hyperflare_recipes.recipes.inkling2.mini_weights import MiniWeightLoader
    from hyperflare_recipes.recipes.inkling2.mini_experts import load_experts
    with MiniWeightLoader(inspect_indexed_checkpoint(snapshot), "cuda:0", shard=TensorParallelShard(0, 1), vision=False) as loader:
        weights = load_experts(loader, layer, shard=loader.shard)
    operation = PreparedSiTUExperts(weights, tokens=4, top_k=8)
    source = torch.randn(4, 2304, dtype=torch.bfloat16, device="cuda")
    ids = torch.arange(32, dtype=torch.int32, device="cuda").reshape(4, 8)
    ids[-1] = -1
    routes = torch.softmax(torch.randn(4, 8, device="cuda"), -1) * 8
    forward = ExpertForward(operation, source, ids, routes)
    cache = ForwardCache(namespace={"model": "mini-experts", "layer": layer}, device="cuda:0",
                         root=tmp_path, compile_workers=1)
    signature = {"decode": GraphSignature("decode", 4, 1)}
    for _ in range(2):
        compiled = cache.prepare_many({"decode": forward}, signature, materialize=lambda: None)["decode"]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            compiled()
        source.normal_()
        expected = operation(source, ids, routes)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(forward.output, expected, rtol=0, atol=0)
        graph.reset()


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires assigned CUDA device")
@pytest.mark.parametrize("endpoint", [127, 128, 129, 1025, 4122, 8191, 8192, 8193])
@pytest.mark.parametrize("drafting", [False, True])
@pytest.mark.parametrize("kv_cache_dtype", ["fp8", "nvfp4"])
@torch.no_grad()
def test_loop_histories_snapshot_branch_restore(snapshot, endpoint, drafting, kv_cache_dtype):
    from ignition import runtime_patches
    runtime_patches.apply()
    from ignition.components.sampling import DeviceRequestState
    from ignition.components.state_transfer import PreparedStateTransfer, StateCommands
    from hyperflare_recipes.recipes.inkling2.pool import ContinuationPool, RankGeometry

    config = ModelConfig.load(snapshot)
    text = config.text.cache_config
    pool = ContinuationPool.allocate(text, RankGeometry.of(text, 1), 8, 5, "cuda:0",
                                     draft=config.draft if drafting else None,
                                     kv_cache_dtype=kv_cache_dtype)
    commands = StateCommands.allocate("cuda:0", capacity=4)
    tables = torch.full((4, endpoint // 128 + 1), 3, dtype=torch.int32, device="cuda")
    tables[1].fill_(2)
    tables[2].fill_(1)
    consumed = pool.region("consumed_tokens")
    requests = DeviceRequestState.allocate("cuda:0", vocab_size=128, capacity=4,
                                          consumed_tokens=consumed[1:5, 0])
    rows = torch.arange(1, 5, device="cuda")[:, None].expand(4, 8).contiguous()
    transfer = PreparedStateTransfer(pool, commands, tables, pages=pool.partial_pages(),
                                    page_tokens=128, state_rows=rows, requests=requests)
    transfer.prepare()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        transfer.validate()
        transfer.apply()

    def replay(operations):
        commands.num_ops.fill_(len(operations))
        for index, (source, destination, slot) in enumerate(operations):
            commands.source_slots[index] = source
            commands.destination_slots[index] = destination
            commands.operation[index] = 0
            commands.expected_consumed[index] = endpoint
            commands.request_slots[index] = slot
        torch.cuda.synchronize()
        before = torch.cuda.memory_stats()
        graph.replay()
        torch.cuda.synchronize()
        after = torch.cuda.memory_stats()
        for key in ("allocation.all.allocated", "allocation.all.freed", "segment.all.allocated", "segment.all.freed"):
            assert before[key] == after[key]
        assert not commands.errors.count_nonzero()

    # Distinct bytes cover every visit's rings and convolution histories.
    pool.backing[1].random_(0, 256)
    consumed[1] = endpoint
    for cache in pool.pages.values():
        cache.random_(0, 256)
    tails = {name: cache[3].clone() for name, cache in pool.partial_pages()} if endpoint % 128 else {}
    expected = pool.backing[1].clone()
    for name, value in tails.items():
        region = pool.layout.region(name)
        expected[region.offset:region.offset + region.nbytes].copy_(value)
    replay([(1, 5, 0)])
    assert torch.equal(pool.backing[5], expected)
    pool.backing[1].fill_(255)
    for cache in pool.pages.values():
        cache.zero_()
    replay([(5, 2, 1), (5, 3, 2)])
    for row in (2, 3, 5):
        assert torch.equal(pool.backing[row], expected)
    for name, cache in pool.partial_pages():
        if tails:
            assert torch.equal(cache[1], tails[name])
            assert torch.equal(cache[2], tails[name])
        assert not cache[3:].count_nonzero()
    graph.reset()


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires assigned CUDA device")
@pytest.mark.parametrize("mode,tokens,live", [("prefill", 256, 137), ("decode", 1, 1), ("verify", 8, 8)])
@torch.no_grad()
def test_mini_global_attention_nvfp4_compiled_replay(snapshot, mode, tokens, live):
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.inkling2.attention import LayerCache, PreparedAttention
    from hyperflare_recipes.recipes.inkling2.mini_weights import MiniWeightLoader
    from hyperflare_recipes.recipes.inkling2.pool import ContinuationPool, RankGeometry
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    if torch.cuda.get_device_capability(0) not in ((12, 0), (12, 1)):
        pytest.skip("nvfp4_4o6k KV cache requires SM120/SM121")
    device = torch.device("cuda", 0)
    layer = 5
    with MiniWeightLoader(inspect_indexed_checkpoint(snapshot), device, shard=TensorParallelShard(0, 1), vision=False) as loader:
        weights = loader.load_layer(layer).attention
        config = loader.config
    text = config.text.cache_config
    geometry = RankGeometry.of(text, 1)
    fp8_pool = ContinuationPool.allocate(text, geometry, 3, 4, device, kv_cache_dtype="fp8")
    nvfp4_pool = ContinuationPool.allocate(text, geometry, 3, 4, device, kv_cache_dtype="nvfp4")
    m = Metadata.allocate(tokens, 1, 4, device)
    torch.manual_seed(43)
    streams = tuple(torch.randn(tokens, text.hidden, device=device, dtype=torch.bfloat16) * 0.25 for _ in weights.projections)
    m.set(
        torch.tensor([0], device=device),
        torch.tensor([live], dtype=torch.int32, device=device),
        torch.tensor([1], device=device),
        torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device=device),
        torch.zeros(1, tokens, dtype=torch.int64, device=device),
        torch.tensor([1], device=device),
    )
    with RecordedPreparationSession(
        device=device,
        checkpoint=f"inkling2-mini-nvfp4-{mode}",
        workload_schema="inkling2-mini-nvfp4",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        fp8_attn = PreparedAttention(
            layer, weights, text, LayerCache.of(fp8_pool, layer), m,
            mode=mode, tokens=tokens, session=session, workspace=arena,
            name="fp8_attn", tuning_page_count=4,
        )
        nvfp4_attn = PreparedAttention(
            layer, weights, text, LayerCache.of(nvfp4_pool, layer), m,
            mode=mode, tokens=tokens, session=session, workspace=arena,
            name="nvfp4_attn", tuning_page_count=4,
        )
        session.tune()
        fp8_out = fp8_attn(streams, m)
        compiled_nvfp4 = compile_forward(lambda: nvfp4_attn(streams, m))
        compiled_nvfp4()
        session.freeze()

        nvfp4_pool.clear_for_preparation()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            nvfp4_out = compiled_nvfp4()
        nvfp4_pool.clear_for_preparation()
        torch.cuda.synchronize()
        allocs = torch.cuda.memory_stats()["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocs

        cos = torch.nn.functional.cosine_similarity(
            nvfp4_out[:live].float().flatten(), fp8_out[:live].float().flatten(), dim=0
        )
        assert torch.isfinite(nvfp4_out[:live]).all()
        assert cos.item() > 0.99, f"inkling2 mini {mode} nvfp4 vs fp8 cos={cos.item():.5f}"
        first = nvfp4_out[:live].clone()
        nvfp4_pool.clear_for_preparation()
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(nvfp4_out[:live], first, rtol=0, atol=0)
        graph.reset()


def test_prepared_residual_mix_tracks_triton_prepared_boolean(monkeypatch):
    """PreparedResidualMix checks boolean triton_prepared rather than CompiledKernel attributes."""
    from types import SimpleNamespace
    from hyperflare_recipes.recipes.inkling2 import residual

    calls = []

    def fake_launch(kernel, compiled, arguments, grid, **options):
        calls.append((kernel, compiled))

    monkeypatch.setattr(residual, "launch_triton", fake_launch)

    mix = residual.PreparedResidualMix.__new__(residual.PreparedResidualMix)
    mix.tokens = 2
    mix.hidden = 4
    mix.streams = 1
    mix.sources = 1
    mix.addend = False
    mix.split_streams = False
    mix.eps = 1e-6
    mix.use_sm103_cuda = False
    mix._sm103_ext = None
    mix.options = {}
    mix.queries = torch.zeros((1, 4), dtype=torch.bfloat16)
    mix.norms = (torch.ones(4, dtype=torch.bfloat16),)
    mix.triton_prepared = True
    # Even if compiled handles are replaced with None or _Unavailable, triton_prepared
    # prevents re-entering _prepare_triton_kernels and avoids Dynamo type guards on CompiledKernel.
    mix.compiled = None
    mix.fused_compiled = None
    mix._prepare_triton_kernels = lambda *_a, **_k: (_ for _ in ()).throw(
        AssertionError("_prepare_triton_kernels must not run when triton_prepared is True")
    )

    src = (torch.zeros((2, 4), dtype=torch.bfloat16),)
    out_mix = mix.mix(src)
    out_fused = mix(src)
    assert len(out_mix) == 1 and out_mix[0].dtype == torch.float32
    assert len(out_fused) == 1 and out_fused[0].dtype == torch.bfloat16
    assert len(calls) == 2

    # When triton_prepared is False, lazy preparation runs and sets triton_prepared = True.
    prepared = []

    def fake_prepare(kernel, args, grid, **opts):
        token = SimpleNamespace(compiled=f"compiled:{kernel.__name__}")
        prepared.append(token)
        return token

    monkeypatch.setattr(residual, "prepare_triton", fake_prepare)
    mix2 = residual.PreparedResidualMix.__new__(residual.PreparedResidualMix)
    mix2.tokens = 2
    mix2.hidden = 4
    mix2.streams = 1
    mix2.sources = 1
    mix2.addend = False
    mix2.split_streams = False
    mix2.eps = 1e-6
    mix2.use_sm103_cuda = False
    mix2._sm103_ext = None
    mix2.options = {}
    mix2._examples = {}
    mix2.queries = torch.zeros((1, 4), dtype=torch.bfloat16)
    mix2.norms = (torch.ones(4, dtype=torch.bfloat16),)
    mix2.compiled = None
    mix2.fused_compiled = None
    mix2.triton_prepared = False
    mix2.mix(src)
    assert mix2.triton_prepared is True
    assert len(prepared) == 2


def test_mini_loop_decoder_non_sampling_prefill_captures_dflash2_taps():
    from types import SimpleNamespace
    from hyperflare_recipes.components.dflash2 import PreparedContextCapture
    from hyperflare_recipes.recipes.inkling2.mini_decoder import PreparedLoopDecoder

    tokens, hidden = 6, 4
    metadata = SimpleNamespace(
        token_ids=torch.tensor([0, 1, 2, 3, 0, 1], dtype=torch.int64),
        positions=torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int64),
        starts=torch.tensor([0], dtype=torch.int32),
        lengths=torch.tensor([tokens], dtype=torch.int32),
        query_start_loc=torch.tensor([0, tokens], dtype=torch.int32),
        sample_indices=torch.tensor([tokens - 1], dtype=torch.int64),
    )
    target_layers = (1, 3, 4)
    decoder = object.__new__(PreparedLoopDecoder)
    decoder.mode = "prefill"
    decoder.sample = False
    decoder.need_output = True
    decoder.vision_state = None
    decoder.vocabulary_parallel = False
    decoder.reduction_dtype = torch.bfloat16
    decoder.reduce = lambda x: x
    decoder.embedding_norm = lambda x: x
    decoder.first_token = torch.tensor([0], dtype=torch.int64)
    decoder.visits = ((0, 0), (1, 0), (2, 0), (3, 0))
    decoder.context_capture = PreparedContextCapture(
        metadata, hidden * len(target_layers), window=4, compact_prefill=True,
    ).functional()
    decoder.logits = None
    decoder.gather = None

    def make_layer(step):
        def layer(state, _m, _cross_pass=None):
            return SimpleNamespace(blocks=state.blocks, partial=state.partial + step), None
        return layer

    decoder.layers = [make_layer(i + 1) for i in range(4)]
    decoder.output_mix = lambda sources: (sources[-1] * 2.0,)
    decoder.weights = SimpleNamespace(
        embedding=torch.arange(4 * hidden, dtype=torch.bfloat16).view(4, hidden),
        draft=object(),
        config=SimpleNamespace(
            text=SimpleNamespace(hidden=hidden, loop=None, valid_vocabulary=4),
            draft=SimpleNamespace(target_layers=target_layers),
        ),
    )

    sampled_hidden, logits, auxiliary, records = decoder(metadata)
    assert sampled_hidden is None
    assert logits is None
    assert records == ()
    assert auxiliary.shape == (4, hidden * len(target_layers))
    # Compact prefill keeps the last 4 live rows (indices 2..5).
    base = decoder.weights.embedding[metadata.token_ids[2:]]
    # Before visit 1: +1; before visit 3: +1+2+3=+6; after visit 3 & output_mix (*2): (base+10)*2.
    assert torch.equal(auxiliary[:, 0:hidden], base + 1)
    assert torch.equal(auxiliary[:, hidden:2 * hidden], base + 6)
    assert torch.equal(auxiliary[:, 2 * hidden:3 * hidden], (base + 10) * 2.0)


def test_prepared_ring_window_tracks_stage_prepared_boolean(monkeypatch):
    """PreparedRingWindow checks boolean _stage_prepared rather than _stage_compiled."""
    from types import SimpleNamespace
    from hyperflare_recipes.recipes.inkling2 import attention

    prepared_kernels = []

    def fake_prepare(kernel, args, grid, **opts):
        token = SimpleNamespace(compiled=f"compiled:{kernel.__name__}")
        prepared_kernels.append(token)
        return token

    launched = []

    def fake_launch(kernel, compiled, arguments, grid, **options):
        launched.append((kernel, compiled))

    monkeypatch.setattr(attention, "prepare_triton", fake_prepare)
    monkeypatch.setattr(attention, "launch_triton", fake_launch)

    requests = 2
    tokens = 4
    kv_heads = 2
    dim = 16
    window = 64
    ring = window - 1
    row_elems = kv_heads * dim
    key_rings = torch.zeros((requests, ring * row_elems), dtype=attention.KV_DTYPE)
    value_rings = torch.zeros((requests, ring * row_elems), dtype=attention.KV_DTYPE)
    key = torch.zeros((tokens, kv_heads, dim), dtype=attention.KV_DTYPE)
    value = torch.zeros((tokens, kv_heads, dim), dtype=attention.KV_DTYPE)
    counts = torch.zeros((requests,), dtype=torch.int32)
    metadata = SimpleNamespace(
        max_query_tokens=tokens,
        state_rows=torch.arange(requests, dtype=torch.int32),
        starts=torch.zeros((requests,), dtype=torch.int32),
        lengths=torch.full((requests,), 2, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 2, 4], dtype=torch.int32),
    )

    verify_ring = attention.PreparedRingWindow(
        key_rings, value_rings, key, value, metadata,
        ring=ring, window=window, tokens=tokens, counts=counts, mode="verify",
    )
    assert verify_ring._stage_prepared is False
    with pytest.raises(RuntimeError, match="prefill mode"):
        verify_ring.stage(key, value, metadata)

    staged_pages = attention.PreparedRingWindow.staged_page_count(window, tokens)
    staged_key = torch.zeros(
        (requests * staged_pages, attention.PAGE_TOKENS, kv_heads, dim),
        dtype=attention.KV_DTYPE,
    )
    staged_value = torch.zeros_like(staged_key)
    staged_lengths = torch.zeros((requests,), dtype=torch.int32)
    prefill_ring = attention.PreparedRingWindow(
        key_rings, value_rings, key, value, metadata,
        ring=ring, window=window, tokens=tokens, counts=counts, mode="prefill",
        staged_key=staged_key, staged_value=staged_value, staged_lengths=staged_lengths,
    )
    assert prefill_ring._stage_prepared is True
    # Replacing _stage_compiled with None simulates worker-serialized _Unavailable:
    # stage() must branch only on _stage_prepared and never guard on _stage_compiled.
    prefill_ring._stage_compiled = None
    out_k, out_v, out_l = prefill_ring.stage(key, value, metadata)
    assert out_k.shape == staged_key.shape
    assert out_v.shape == staged_value.shape
    assert out_l.shape == staged_lengths.shape
    assert len(launched) == 1
    assert launched[0][0] is attention._stage_kv_kernel


def test_prepared_situ_experts_validation_and_scale_registry(monkeypatch):
    import gc
    from types import SimpleNamespace
    from b12x.moe import situ_moe
    from hyperflare_recipes.components import situ_experts
    from ignition.preparation.tensor_metadata import NumericStorage

    dummy_weights = SimpleNamespace(
        w13=torch.empty((2, 32, 16), dtype=torch.uint8),
        s13=torch.empty((2, 1, 16 * (1 + 1)), dtype=torch.uint8),
        g13=torch.ones((2, 2), dtype=torch.float32),
        w2=torch.empty((2, 32, 8), dtype=torch.uint8),
        s2=torch.empty((2, 1, 16 * (1 + 1)), dtype=torch.uint8),
        g2=torch.ones((2, 2), dtype=torch.float32),
        nvfp4=True,
    )
    with pytest.raises(ValueError, match="both session and workspace"):
        situ_experts.PreparedSiTUExperts(dummy_weights, tokens=4, top_k=2, session=object(), workspace=None)
    with pytest.raises(ValueError, match="both session and workspace"):
        situ_experts.PreparedSiTUExperts(dummy_weights, tokens=4, top_k=2, session=None, workspace=object())

    partial_csf = SimpleNamespace(
        **vars(dummy_weights),
        s13_exc=torch.empty((0,), dtype=torch.uint32),
        s13_slab_offsets=torch.zeros((3,), dtype=torch.int32),
        s2_exc=None,
        s2_slab_offsets=None,
    )
    with pytest.raises(ValueError, match="s13 and s2 exception records and slab offsets"):
        situ_experts.PreparedSiTUExperts(partial_csf, tokens=4, top_k=2)

    # _prepare_scale_operand records fixed, exceptions, and slab_offsets as numeric tensors.
    fixed = torch.zeros((2, 1, 16 * 2), dtype=torch.uint8)
    exc = torch.empty((0,), dtype=torch.uint32)
    slab_offsets = torch.zeros((3,), dtype=torch.int32)
    with NumericStorage() as numeric:
        prepared_csf = situ_experts._prepare_scale_operand(
            None, fixed, exc, slab_offsets,
            has_csf=True, is_mxfp8=False, num_experts=2, rows=16, k=32,
        )
    ranges = numeric.ranges()
    assert any(lo <= fixed.data_ptr() and fixed.data_ptr() + fixed.nbytes <= hi for lo, hi in ranges)
    assert any(lo <= slab_offsets.data_ptr() and slab_offsets.data_ptr() + slab_offsets.nbytes <= hi for lo, hi in ranges)

    # _resolve_runtime_scale fails closed on missing or mismatched scale descriptors.
    assert situ_experts._resolve_runtime_scale(
        prepared_csf, fixed, exc, slab_offsets, has_csf=True, is_mxfp8=False
    ) is prepared_csf
    other_fixed = fixed.clone()
    with pytest.raises(RuntimeError, match="PreparedCsfScales"):
        situ_experts._resolve_runtime_scale(
            prepared_csf, other_fixed, exc, slab_offsets, has_csf=True, is_mxfp8=False
        )
    with pytest.raises(RuntimeError, match="exception records and slab offsets"):
        situ_experts._resolve_runtime_scale(
            prepared_csf, fixed, None, slab_offsets, has_csf=True, is_mxfp8=False
        )

    mxfp8_grid = torch.full((2, 16, 1), 127, dtype=torch.uint8)
    prepared_mx = situ_moe.prepare_mxfp8_scale(mxfp8_grid, num_experts=2, rows=16, k=32)
    assert situ_experts._resolve_runtime_scale(
        prepared_mx, mxfp8_grid, None, None, has_csf=False, is_mxfp8=True
    ) is prepared_mx
    with pytest.raises(RuntimeError, match="PreparedMxfp8Scale"):
        situ_experts._resolve_runtime_scale(
            prepared_mx, mxfp8_grid.clone(), None, None, has_csf=False, is_mxfp8=True
        )
    with pytest.raises(RuntimeError, match="PreparedMxfp8Scale"):
        situ_experts._resolve_runtime_scale(
            None, mxfp8_grid, None, None, has_csf=False, is_mxfp8=True
        )

    # _PREPARED_SCALES is keyed weakly by plan and separates layers by scale pointers.
    class DummyPlan:
        pass

    plan = DummyPlan()
    s13_a, s2_a = fixed, other_fixed
    s13_b, s2_b = fixed.clone(), other_fixed.clone()
    situ_experts._register_prepared_scales(plan, s13_a, s2_a, "a13", "a2")
    situ_experts._register_prepared_scales(plan, s13_b, s2_b, "b13", "b2")
    assert situ_experts._PREPARED_SCALES[plan][(s13_a.data_ptr(), s2_a.data_ptr())] == ("a13", "a2")
    assert situ_experts._PREPARED_SCALES[plan][(s13_b.data_ptr(), s2_b.data_ptr())] == ("b13", "b2")
    del plan
    gc.collect()
    assert not any(isinstance(k, DummyPlan) for k in situ_experts._PREPARED_SCALES)


def test_prepared_situ_experts_standalone_csf_closes_session_on_error(monkeypatch):
    from types import SimpleNamespace
    from b12x.moe import situ_moe
    from hyperflare_recipes.components import situ_experts

    exc = torch.empty((0,), dtype=torch.uint32)
    fixed13 = torch.zeros((2, 4, 16 * 3), dtype=torch.uint8)
    slab13 = torch.zeros((9,), dtype=torch.int32)
    fixed2 = torch.zeros((2, 4, 16 * 2), dtype=torch.uint8)
    slab2 = torch.zeros((9,), dtype=torch.int32)
    csf_weights = SimpleNamespace(
        w13=torch.empty((2, 64, 32), dtype=torch.uint8),
        s13=fixed13,
        g13=torch.ones((2, 2), dtype=torch.float32),
        w2=torch.empty((2, 64, 16), dtype=torch.uint8),
        s2=fixed2,
        g2=torch.ones((2, 2), dtype=torch.float32),
        nvfp4=True,
        s13_exc=exc,
        s13_slab_offsets=slab13,
        s2_exc=exc,
        s2_slab_offsets=slab2,
        s13_prepared=situ_moe.PreparedCsfScales(
            fixed=fixed13, exceptions=exc, slab_offsets=slab13, num_experts=2, rows=64, cols=4
        ),
        s2_prepared=situ_moe.PreparedCsfScales(
            fixed=fixed2, exceptions=exc, slab_offsets=slab2, num_experts=2, rows=64, cols=2
        ),
    )

    events = {}

    class DummyPlan:
        def request(self, *, name, prepare_call, benchmark_call=None):
            events["request_name"] = name
            events["prepare_call"] = prepare_call
            events["benchmark_call"] = benchmark_call
            return ("req", name, prepare_call, benchmark_call)

        def scratch_specs(self):
            raise RuntimeError("boom in scratch_specs")

    class DummySession:
        def __init__(self, **kwargs):
            events["session_kwargs"] = kwargs
            events["closed"] = False

        def __enter__(self):
            events["entered"] = True
            return self

        def prepare(self, requests):
            events["prepared_requests"] = requests

        def close(self):
            events["closed"] = True

    monkeypatch.setattr(situ_moe, "is_supported", lambda device: True)
    monkeypatch.setattr(situ_moe, "supports", lambda **kwargs: True)
    monkeypatch.setattr(situ_moe, "plan", lambda caps: DummyPlan())
    monkeypatch.setattr(situ_experts, "PreparationSession", DummySession)

    with pytest.raises(RuntimeError, match="boom in scratch_specs"):
        situ_experts.PreparedSiTUExperts(csf_weights, tokens=4, top_k=2)

    assert events["session_kwargs"] == {"device": torch.device("cpu"), "autotune": False, "compile_workers": 0}
    assert events["entered"] is True
    assert events["closed"] is True
    assert callable(events["prepare_call"])
    assert callable(events["benchmark_call"])


def test_prepared_situ_experts_supplies_benchmark_call_for_multicandidate_racing(monkeypatch):
    from types import SimpleNamespace
    from b12x.moe import situ_moe
    from b12x.preparation import scratch_buffer_spec
    from ignition.preparation.scratch import ScratchArena
    from hyperflare_recipes.components import situ_experts

    dummy_weights = SimpleNamespace(
        w13=torch.empty((4, 64, 32), dtype=torch.uint8),
        s13=torch.empty((4, 64, 4), dtype=torch.float8_e4m3fn),
        g13=torch.ones((2, 4), dtype=torch.float32),
        w2=torch.empty((4, 64, 16), dtype=torch.uint8),
        s2=torch.empty((4, 64, 2), dtype=torch.float8_e4m3fn),
        g2=torch.ones((2, 4), dtype=torch.float32),
        nvfp4=True,
    )

    recorded_requests = []
    cached_resources = {}
    arena = ScratchArena(torch.device("cpu"), overlap=False)
    session = object()

    class DummyPlan:
        def request(self, *, name, prepare_call, benchmark_call):
            return SimpleNamespace(name=name, prepare_call=prepare_call, benchmark_call=benchmark_call)

    monkeypatch.setattr(situ_moe, "is_supported", lambda device: True)
    monkeypatch.setattr(situ_moe, "supports", lambda **kwargs: True)
    monkeypatch.setattr(situ_moe, "plan", lambda caps: DummyPlan())
    monkeypatch.setattr(situ_experts, "declare", lambda sess, reqs: recorded_requests.extend(reqs))
    monkeypatch.setattr(situ_experts, "register_finalizer", lambda sess, cb: None)
    monkeypatch.setattr(
        situ_experts,
        "benchmark_resource",
        lambda sess, key, factory: cached_resources.setdefault(key, factory()),
    )

    situ_experts.PreparedSiTUExperts(
        dummy_weights, tokens=4, top_k=2, session=session, workspace=arena, name="prefill.layer0.experts",
    )
    req, = recorded_requests
    assert callable(req.benchmark_call)

    observed = []
    state = SimpleNamespace(
        scratch_specs=lambda: (scratch_buffer_spec("work", nbytes=16, device=torch.device("cpu"), alignment=16),),
        bind=lambda **kwargs: SimpleNamespace(**kwargs),
        run=lambda binding: observed.append(binding),
    )
    call1 = req.benchmark_call(state)
    call2 = req.benchmark_call(state)
    assert call1.output.shape == (4, 64)
    assert call1.output.dtype == torch.bfloat16
    assert call1.output.data_ptr() == call2.output.data_ptr()
    assert callable(call1.produce)
    assert len(call1.benchmark_producers) >= 1
    assert arena in call1.owners
    assert any(hasattr(owner, "routes") for owner in call1.owners)

    call1.produce()
    call1.run()
    assert len(observed) == 1
    binding = observed[0]
    assert binding.x.shape == (4, 64) and torch.isfinite(binding.x).all() and binding.x.std() > 0
    assert binding.ids.shape == (4, 2) and binding.ids.dtype == torch.int32
    assert (binding.ids >= 0).all() and (binding.ids < 4).all()
    assert binding.weights.shape == (4, 2) and binding.weights.dtype == torch.float32
    assert binding.output is call1.output
    arena.finalize()
    arena.freeze()
    arena.release_preparation()


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires assigned CUDA device")
@pytest.mark.parametrize("layer,compression", [(0, None), (0, "csf"), (20, None)])
@pytest.mark.parametrize("tokens", [1, 4, 64, 8192])
@torch.no_grad()
def test_b12x_situ_moe_checkpoint_accuracy_and_graph_replay(snapshot, layer, compression, tokens):
    from ignition import runtime_patches
    runtime_patches.apply()
    from b12x.moe import situ_moe
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.components.situ_experts import PreparedSiTUExperts
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tensor_metadata import NumericStorage
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.recipes.inkling2.mini_weights import MiniWeightLoader
    from hyperflare_recipes.recipes.inkling2.mini_experts import load_experts

    device = torch.device("cuda:0")
    with NumericStorage() as numeric:
        with MiniWeightLoader(inspect_indexed_checkpoint(snapshot), "cuda:0", shard=TensorParallelShard(0, 1), vision=False) as loader:
            dense_experts = load_experts(loader, layer, shard=loader.shard)
            experts = (dense_experts if compression is None
                       else load_experts(loader, layer, shard=loader.shard, scale_compression=compression))
        if compression == "csf":
            assert experts.s13_exc is not None and experts.s2_exc is not None
            assert isinstance(experts.s13_prepared, situ_moe.PreparedCsfScales)
            assert isinstance(experts.s2_prepared, situ_moe.PreparedCsfScales)
            assert experts.s13.nbytes + experts.s13_exc.nbytes + experts.s13_slab_offsets.nbytes < dense_experts.s13.nbytes
            ranges = numeric.ranges()
            for tensor in (
                experts.s13, experts.s13_exc, experts.s13_slab_offsets,
                experts.s2, experts.s2_exc, experts.s2_slab_offsets,
            ):
                if tensor.nbytes:
                    assert any(
                        lo <= tensor.data_ptr() and tensor.data_ptr() + tensor.nbytes <= hi
                        for lo, hi in ranges
                    )
        elif not experts.nvfp4:
            assert isinstance(experts.s13_prepared, situ_moe.PreparedMxfp8Scale)
            assert isinstance(experts.s2_prepared, situ_moe.PreparedMxfp8Scale)

    triton_op = PreparedSiTUExperts(dense_experts, tokens=tokens, top_k=8)
    arena = ScratchArena(device)
    with RecordedPreparationSession(
        device=device, checkpoint="test", workload_schema="inkling2", numerical_policy="default", autotune_effort="off"
    ) as session:
        session.register_scratch(arena)
        b12x_op = PreparedSiTUExperts(experts, tokens=tokens, top_k=8, session=session, workspace=arena,
                                      name=f"test_situ_l{layer}_{compression}_{tokens}")
        assert b12x_op.plan is not None
        session.tune()
        arena.release_preparation()

        torch.manual_seed(917 + layer + tokens)
        x = (torch.randn(tokens, 2304, device=device) * 0.25).to(torch.bfloat16)
        ids = torch.stack([torch.randperm(128, device=device)[:8] for _ in range(tokens)]).to(torch.int32)
        ids[-1] = -1
        rw = torch.softmax(torch.randn(tokens, 8, device=device), -1) * 8

        expected = triton_op(x, ids, rw)
        actual = b12x_op(x, ids, rw)
        assert torch.isfinite(actual).all()
        assert torch.count_nonzero(actual[-1]) == 0
        if tokens > 1:
            cos = torch.nn.functional.cosine_similarity(actual.float().flatten(), expected.float().flatten(), dim=0).item()
            assert cos > 0.999, f"layer={layer} compression={compression} tokens={tokens} cos={cos:.6f}"
        else:
            # All rows inactive at tokens=1 with ids[-1]=-1; also check an active single token.
            ids_live = torch.arange(8, device=device, dtype=torch.int32).reshape(1, 8)
            expected_live = triton_op(x, ids_live, rw)
            actual_live = b12x_op(x, ids_live, rw)
            assert torch.isfinite(actual_live).all()
            cos = torch.nn.functional.cosine_similarity(
                actual_live.float().flatten(), expected_live.float().flatten(), dim=0
            ).item()
            assert cos > 0.999, f"layer={layer} compression={compression} tokens=1 cos={cos:.6f}"
            ids.copy_(ids_live)

        # CUDA graph capture & replay check (bit-exact in decode; tight ULP tolerance for atomicAdd prefill).
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            _ = b12x_op(x, ids, rw)
        torch.cuda.current_stream(device).wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graphed = b12x_op(x, ids, rw)
        x.normal_(std=0.25)
        eager = b12x_op(x, ids, rw)
        graph.replay()
        torch.cuda.synchronize()
        if tokens <= 16:
            torch.testing.assert_close(graphed, eager, rtol=0, atol=0)
        else:
            replay_cos = torch.nn.functional.cosine_similarity(
                graphed.float().flatten(), eager.float().flatten(), dim=0
            ).item()
            assert replay_cos > 0.99999, f"replay cos={replay_cos:.6f}"
            torch.testing.assert_close(graphed, eager, rtol=1e-2, atol=2e-2)
        graph.reset()


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires assigned CUDA device")
@torch.no_grad()
def test_b12x_situ_moe_standalone_csf_replay(snapshot):
    from ignition import runtime_patches
    runtime_patches.apply()
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.components.situ_experts import PreparedSiTUExperts
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from hyperflare_recipes.recipes.inkling2.mini_weights import MiniWeightLoader
    from hyperflare_recipes.recipes.inkling2.mini_experts import load_experts

    device = torch.device("cuda:0")
    with MiniWeightLoader(inspect_indexed_checkpoint(snapshot), "cuda:0", shard=TensorParallelShard(0, 1), vision=False) as loader:
        dense_experts = load_experts(loader, 0, shard=loader.shard)
        csf_experts = load_experts(loader, 0, shard=loader.shard, scale_compression="csf")

    triton_op = PreparedSiTUExperts(dense_experts, tokens=4, top_k=8)
    standalone_op = PreparedSiTUExperts(csf_experts, tokens=4, top_k=8)
    assert standalone_op.plan is not None

    torch.manual_seed(917)
    x = (torch.randn(4, 2304, device=device) * 0.25).to(torch.bfloat16)
    ids = torch.arange(32, device=device, dtype=torch.int32).reshape(4, 8)
    ids[-1] = -1
    rw = torch.softmax(torch.randn(4, 8, device=device), -1) * 8

    expected = triton_op(x, ids, rw)
    actual = standalone_op(x, ids, rw)
    assert torch.isfinite(actual).all()
    assert torch.count_nonzero(actual[-1]) == 0
    cos = torch.nn.functional.cosine_similarity(actual.float().flatten(), expected.float().flatten(), dim=0).item()
    assert cos > 0.999

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graphed = standalone_op(x, ids, rw)
    x.normal_(std=0.25)
    eager = standalone_op(x, ids, rw)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(graphed, eager, rtol=0, atol=0)
    graph.reset()


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires assigned CUDA device")
@pytest.mark.parametrize("layer,compression", [(0, None), (0, "csf"), (20, None)])
@torch.no_grad()
def test_b12x_situ_moe_compiled_catalog_restore(snapshot, tmp_path, layer, compression):
    from ignition import runtime_patches
    runtime_patches.apply()
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.components.situ_experts import PreparedSiTUExperts
    from ignition.preparation.aot import ForwardCache
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from ignition.preparation.execution import GraphSignature
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.recipes.inkling2.mini_weights import MiniWeightLoader
    from hyperflare_recipes.recipes.inkling2.mini_experts import load_experts

    device = torch.device("cuda:0")
    with MiniWeightLoader(inspect_indexed_checkpoint(snapshot), "cuda:0", shard=TensorParallelShard(0, 1), vision=False) as loader:
        weights = load_experts(loader, layer, shard=loader.shard, scale_compression=compression)

    arena = ScratchArena(device)
    with RecordedPreparationSession(
        device=device, checkpoint="test", workload_schema="inkling2", numerical_policy="default", autotune_effort="off"
    ) as session:
        session.register_scratch(arena)
        operation = PreparedSiTUExperts(weights, tokens=4, top_k=8, session=session, workspace=arena,
                                        name=f"aot_situ_l{layer}_{compression}")
        assert operation.plan is not None
        session.tune()
        arena.release_preparation()

        source = (torch.randn(4, 2304, dtype=torch.bfloat16, device=device) * 0.25)
        ids = torch.arange(32, dtype=torch.int32, device=device).reshape(4, 8)
        ids[-1] = -1
        routes = torch.softmax(torch.randn(4, 8, device=device), -1) * 8
        forward = ExpertForward(operation, source, ids, routes)
        cache = ForwardCache(
            namespace={"model": "mini-b12x-experts", "layer": layer, "compression": compression or "native"},
            device="cuda:0", root=tmp_path, compile_workers=1,
        )
        signature = {"decode": GraphSignature("decode", 4, 1)}
        for _ in range(2):
            compiled = cache.prepare_many({"decode": forward}, signature, materialize=lambda: None)["decode"]
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                compiled()
            torch.cuda.current_stream(device).wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                compiled()
            source.normal_(std=0.25)
            expected = operation(source, ids, routes)
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(forward.output, expected, rtol=0, atol=0)
            graph.reset()


@pytest.mark.parametrize("mode", ["decode", "prefill", "verify"])
def test_inkling2_decode_wires_fused_causal_convolution_commit(mode):
    """Inkling-2 attention/decoder/loop layers use fused forward_and_commit only in decode mode."""
    from types import SimpleNamespace
    from hyperflare_recipes.recipes.inkling2.attention import PreparedAttention, RELATIVE_RANK
    from hyperflare_recipes.recipes.inkling2.decoder import PreparedLayer, ResidualState
    from hyperflare_recipes.recipes.inkling2.mini_decoder import PreparedLoopLayer

    class RecordingConv:
        def __init__(self, name):
            self.name = name
            self.calls = []

        def __call__(self, source, metadata, *, dynamic=None, addend0=None, addend1=None):
            self.calls.append(("forward", dynamic is not None))
            return source, f"{self.name}-prev"

        def commit(self, previous, source, metadata, *, counts=None):
            self.calls.append(("commit", previous))

        def forward_and_commit(self, source, metadata, *, dynamic=None, addend0=None, addend1=None):
            self.calls.append(("forward_and_commit", dynamic is not None))
            return source

    expected = {
        "decode": [("forward_and_commit", False)],
        "prefill": [("forward", False), ("commit", "{name}-prev")],
        "verify": [("forward", False)],
    }

    # 1) PreparedAttention.project (local + global)
    for local in (True, False):
        attn = object.__new__(PreparedAttention)
        torch.nn.Module.__init__(attn)
        attn.mode = mode
        attn.local = local
        attn.heads, attn.kv_heads, attn.dim = 2, 1, 4
        attn.text = SimpleNamespace(
            convolution_width=4, log_scaling_floor=1.0, log_scaling_alpha=0.0,
            qk_clip=1e6, relative_clip=1e6,
        )
        attn.weights = SimpleNamespace(
            query_clip_scale=torch.ones(1, dtype=torch.float32),
            relative_clip_scale=torch.ones(1, dtype=torch.float32),
        )
        attn.key_convolution = RecordingConv("key")
        attn.value_convolution = RecordingConv("value")
        attn.value_norm = lambda x: x
        parts = {
            "query": torch.zeros((2, 8), dtype=torch.bfloat16),
            "key": torch.zeros((2, 4), dtype=torch.bfloat16),
            "value": torch.zeros((2, 4), dtype=torch.bfloat16),
            "relative": torch.zeros((2, 2 * RELATIVE_RANK), dtype=torch.bfloat16),
            "sink": torch.zeros((2, 2), dtype=torch.bfloat16),
            "gate": torch.zeros((2, 8), dtype=torch.bfloat16),
        }
        if not local:
            parts["key_lags"] = torch.zeros((2, 4), dtype=torch.bfloat16)
            parts["value_lags"] = torch.zeros((2, 4), dtype=torch.bfloat16)
        attn.projections = [lambda x: x]
        attn.columns = SimpleNamespace(split=lambda outs: parts)
        meta = SimpleNamespace(
            positions=torch.zeros((2,), dtype=torch.int32),
            state_rows=torch.arange(2, dtype=torch.int32),
        )
        out = attn.project((torch.zeros((2, 8), dtype=torch.bfloat16),), meta)
        want_dyn = not local
        for name, conv in (("key", attn.key_convolution), ("value", attn.value_convolution)):
            if mode == "decode":
                assert conv.calls == [("forward_and_commit", want_dyn)]
                assert out[f"{name}_previous"] is None
            elif mode == "prefill":
                assert conv.calls == [("forward", want_dyn), ("commit", f"{name}-prev")]
                assert out[f"{name}_previous"] == f"{name}-prev"
            else:
                assert conv.calls == [("forward", want_dyn)]
                assert out[f"{name}_previous"] == f"{name}-prev"

        if mode != "verify":
            with pytest.raises(ValueError, match="verify mode"):
                attn.commit(out, torch.ones((2,), dtype=torch.int32), meta)

    # 2) PreparedLayer & PreparedLoopLayer
    for cls in (PreparedLayer, PreparedLoopLayer):
        layer = object.__new__(cls)
        torch.nn.Module.__init__(layer)
        layer.mode = mode
        layer.layer = 1
        layer.weights = None
        layer.rows = None
        layer.text = SimpleNamespace(residual_block=4)
        layer.input_mix = lambda xs: (xs[-1],)
        layer.input_norms = ()
        layer.gates = ()
        layer.shared_qkv_cat = None
        layer.attention = SimpleNamespace(
            attend=lambda streams, m, verify_batch=None: (None, torch.zeros((2, 4), dtype=torch.bfloat16), "attn-vals")
        )
        layer.reduction = lambda x: x
        layer.reduction_dtype = torch.bfloat16
        layer.router_dtype = torch.float32
        layer.attention_convolution = RecordingConv("attn")
        layer.mlp_convolution = RecordingConv("mlp")
        layer.mlp_mix = lambda xs, **kw: (xs[-1],)
        layer.router_projection = lambda x: x
        layer.router = lambda x, **kw: SimpleNamespace(ids=None, weights=None)
        layer.experts = lambda x, ids, w: torch.zeros((2, 4), dtype=torch.bfloat16)
        state = ResidualState(blocks=(), partial=torch.zeros((2, 4), dtype=torch.bfloat16))
        meta = SimpleNamespace(
            live_counts=torch.tensor([2], dtype=torch.int32),
            state_rows=torch.arange(2, dtype=torch.int32),
        )
        _, records = layer(state, meta)
        for name, conv, prev in (
            ("attn", layer.attention_convolution, records[1]),
            ("mlp", layer.mlp_convolution, records[3]),
        ):
            want = [(op, arg.format(name=name) if isinstance(arg, str) else arg) for op, arg in expected[mode]]
            assert conv.calls == want
            assert (prev is None) if mode == "decode" else (prev == f"{name}-prev")
        if mode != "verify":
            with pytest.raises(ValueError, match="verify mode"):
                layer.commit(records, torch.ones((2,), dtype=torch.int32), meta)
