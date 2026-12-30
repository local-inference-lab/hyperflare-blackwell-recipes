# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""MiniMax M3 TP4 cache planning, sparse reader admission and continuation storage."""

from dataclasses import replace
import json
from types import SimpleNamespace

import pytest
import torch
from b12x.attention import paged_decode, paged_kv_write, paged_nvfp4
from b12x.attention.paged_nvfp4._preparation import PreparedPagedNVFP4
from ignition import planning
from ignition.cli import parse_args, preparation
from ignition.errors import UsageError
from ignition.preparation import runtime_core_pb2 as proto
from ignition.preparation.contract import CodecEncoding
from ignition.preparation.scratch import ScratchArena

from hyperflare_recipes.components.paged_attention import PreparedPagedAttention
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes import recipes, resolve
from hyperflare_recipes.recipes.minimax_m3 import bootstrap, contract, decoder
from hyperflare_recipes.recipes.minimax_m3.config import ModelConfig
from hyperflare_recipes.recipes.minimax_m3.draft import DraftConfig
from hyperflare_recipes.recipes.minimax_m3.frontend import FRONTEND
from hyperflare_recipes.recipes.minimax_m3.pool import ContinuationPool, page_bytes
from tests.components.test_prepare_call_scratch_release import _recording_session
from tests.recipes.test_minimax_m3 import configuration


SHARD = TensorParallelShard(0, 4)


def _plan(*flags):
    model = resolve("minimax-m3-1-flash")
    args = parse_args(["export", model.checkpoint.alias, "--gpus", "0-3", *flags], recipes=recipes())
    parameters = preparation.resolve_parameters(model, args)
    gpus = tuple(planning.Gpu(i, "SM120", f"GPU-{i}", 96 << 30, 95 << 30, (12, 0)) for i in range(4))
    return planning.plan(model.recipe, model.checkpoint, gpus, selected=(0, 1, 2, 3), parameters=parameters)


def _target(*, draft=False):
    raw = configuration()
    text = raw["text_config"]
    text.update(hidden_size=6144, num_hidden_layers=60, moe_layer_freq=[0] * 3 + [1] * 57)
    text["sparse_attention_config"].update(sparse_attention_freq=[1] * 60, sparse_disable_index_value=[1] * 60)
    taps = (4, 15, 28, 41, 55)
    model = ModelConfig.from_dict(raw, target_layers=taps)
    if draft:
        model = replace(model, draft=DraftConfig(dict(num_hidden_layers=5, sliding_window=4096,
                                                      num_key_value_heads=4, head_dim=128), {}, taps))
    return model


@pytest.mark.parametrize("draft", [False, True])
@pytest.mark.parametrize("vision", [False, True])
def test_rank_costs_match_paged_and_saved_target_planes(draft, vision):
    flags = [] if draft else ["--no-mtp"]
    if not vision:
        flags.append("--language-model-only")
    fp8 = _plan(*flags)
    nvfp4 = _plan(*flags, "--kv-cache-dtype", "nvfp4")
    model = _target(draft=draft)
    original = ContinuationPool.for_model(model, SHARD, 2, 2, "meta")
    pool = ContinuationPool.for_model(model, SHARD, 2, 2, "meta", kv_cache_dtype="nvfp4")
    index = sum(t[0].nbytes for name, t in pool.partial_pages() if name.endswith(".index"))
    assert index == 60 * 128 * 128
    assert fp8.costs.page_bytes == page_bytes(model, SHARD) == 2_949_120
    assert nvfp4.costs.page_bytes == page_bytes(model, SHARD, kv_cache_dtype="nvfp4") == 2_088_960
    assert (nvfp4.costs.page_bytes - index) * 16 == (fp8.costs.page_bytes - index) * 9
    assert fp8.costs.state_row_bytes == original.layout.row_bytes
    assert nvfp4.costs.state_row_bytes == pool.layout.row_bytes == original.layout.row_bytes - 860_160
    assert nvfp4.weights_bytes == fp8.weights_bytes
    assert nvfp4.pages > fp8.pages
    for region in original.layout.regions:
        if region.name not in original.pages or region.name.endswith(".index"):
            saved = pool.layout.region(region.name)
            assert (saved.shape, saved.dtype) == (region.shape, region.dtype)
    if draft:
        assert pool.region("draft4.value").dtype == torch.float8_e4m3fn
    bootstrap.validate_nvfp4_readers(model, SHARD, prefill_tokens=4096, widths=range(1, 9))


def test_manifest_omits_fp8_and_reproduces_only_explicit_nvfp4():
    plain, explicit, packed = (_plan(*flags) for flags in (
        (), ("--kv-cache-dtype", "fp8"), ("--kv-cache-dtype", "nvfp4")))
    assert plain.to_dict()["kv_cache_dtype"] == explicit.to_dict()["kv_cache_dtype"] == "fp8"
    assert packed.to_dict()["kv_cache_dtype"] == "nvfp4"
    defaults = plain.parameters.manifest_parameters(plain.parameter_context)
    assert explicit.parameters.manifest_parameters(explicit.parameter_context) == defaults
    assert not any(key == "kv_cache_dtype" for key, _, _ in defaults)
    assert "--kv-cache-dtype" not in explicit.parameters.reproduction_args(explicit.parameter_context)
    entries = packed.parameters.manifest_parameters(packed.parameter_context)
    assert [entry for entry in entries if entry[0] != "kv_cache_dtype"] == defaults
    assert [(scope.value, value) for key, scope, value in entries if key == "kv_cache_dtype"] == [
        ("PREPARATION_PARAMETER_SCOPE_DEPLOYMENT", "nvfp4")]
    args = packed.parameters.reproduction_args(packed.parameter_context)
    assert args[args.index("--kv-cache-dtype") + 1] == "nvfp4"
    with pytest.raises(UsageError, match="SM120"):
        packed.parameters.validate(replace(packed.parameter_context,
            gpus=tuple(replace(gpu, capability=(10, 3)) for gpu in packed.gpus)))


def test_index_and_four_nvfp4_planes_have_independent_lossless_tails():
    model = ModelConfig.from_dict(configuration())
    pool = ContinuationPool.for_model(model, SHARD, 3, 3, "cpu", kv_cache_dtype="nvfp4")
    buffers = {}
    cache = contract.prepare({}, buffers, pool, vocabulary=model.vocabulary, frontend=FRONTEND)["cache"]
    fields = cache["codec_layout"]["fields"]
    full = {f["buffer"]: f for f in fields if f["buffer"].startswith("cache.")}
    tails = {f["offset"]: f for f in fields if f["buffer"] == "state_pool"}
    kinds = {r["storage"]["buffer"]: r["kind"] for r in cache["regions"]}
    for layer in range(model.layers):
        prefix = f"layer{layer}"
        views = pool.nvfp4_kv_views(prefix, page_tokens=128, kv_heads=1, head_dim=128)
        index = pool.cache(layer, "index")
        assert index.shape == (3, 128, 128) and index.dtype == torch.float8_e4m3fn
        for name, view, width in zip(("key", "key_scales", "value", "value_scales", "index"),
                                     (*views, index), (64, 8, 64, 8, 128), strict=True):
            region = pool.layout.region(f"{prefix}.{name}")
            field = f"cache.{region.name}"
            assert kinds[field] == (proto.PAGED_LATENT if name == "index" else proto.PAGED_KEY_VALUE)
            assert full[field]["encoding"] == tails[region.offset]["encoding"] == CodecEncoding.BYTES
            assert full[field]["length"] == tails[region.offset]["length"] == region.nbytes == 128 * width
            assert view.data_ptr() == buffers[field].data_ptr()
            if name != "index":
                assert view.shape == (3, 128, 1, width) and view.dtype == torch.uint8
                paged_kv_write.check_layout(name, view, device=view.device, rank=4, align=8)
            view.view(torch.uint8)[1].fill_(layer + width)
            pool.region(region.name)[2].copy_(pool.pages[region.name][1])
            assert not pool.pages[region.name][2].count_nonzero()
            assert (pool.region(region.name)[2] == layer + width).all()
    assert len({page.data_ptr() for page in pool.pages.values()}) == 10


@pytest.mark.parametrize("dtype,heads,encoding", [("fp8", 16, CodecEncoding.FP8_PAGE_512), ("nvfp4", 32, CodecEncoding.BYTES)])
def test_equal_size_key_and_value_planes_use_their_storage_codec(dtype, heads, encoding):
    raw = configuration()
    text = raw["text_config"]
    text.update(num_attention_heads=16 * heads, num_key_value_heads=heads)
    text["sparse_attention_config"]["sparse_num_index_heads"] = heads
    model = ModelConfig.from_dict(raw)
    pool = ContinuationPool.for_model(model, SHARD, 2, 2, "cpu", kv_cache_dtype=dtype)
    cache = contract.prepare({}, {}, pool, vocabulary=model.vocabulary, frontend=FRONTEND)["cache"]
    fields = {(f["buffer"], f["offset"]): f["encoding"] for f in cache["codec_layout"]["fields"]}
    for name in ("layer0.key", "layer0.value"):
        region = pool.layout.region(name)
        assert region.shape == (128 * 512,)
        assert fields["cache." + name, 0] == fields["state_pool", region.offset] == encoding


def test_ragged_slots_cross_pages_skip_inactive_rows_and_follow_remapping():
    metadata = Metadata.pack(torch.tensor([127, 12, 255]), torch.tensor([2, 0, 2]),
        torch.tensor([1, 2, 3]), torch.tensor([[4, 1, -1], [-1, -1, -1], [0, 2, 3]], dtype=torch.int32),
        torch.zeros((3, 2), dtype=torch.int64), torch.tensor([3]), token_capacity=6, max_query_tokens=2)
    assert decoder._kv_slots(metadata).tolist() == [639, 128, 383, 384, -1, -1]
    metadata.page_table[2, 2] = -1
    assert decoder._kv_slots(metadata).tolist() == [639, 128, 383, -1, -1, -1]


@pytest.mark.parametrize("dtype", ["fp8", "nvfp4"])
def test_decoder_layers_forward_only_explicit_kv_slots(dtype):
    hidden = torch.tensor([[1.], [2.]])
    mapping = torch.tensor([129, 0]) if dtype == "nvfp4" else None

    def fp8(source, *, metadata, lengths, schedule_storage):
        return source.square()

    def nvfp4(source, *, metadata, lengths, schedule_storage, slots):
        assert slots is mapping
        return source.square()

    attention = nvfp4 if dtype == "nvfp4" else fp8
    prepared = object.__new__(decoder.PreparedDecoderLayer)
    prepared.fused = True
    prepared.attention = attention
    prepared.attention_reduce = prepared.final_reduce = None
    prepared.post_norm = lambda attended, residual: residual.add_(attended)
    prepared.feed_forward = lambda source, **kwargs: source
    prepared.output_norm = lambda projected, residual, *, input_addend: residual + projected

    identity = torch.nn.Identity()
    canonical = object.__new__(decoder.CanonicalPreparedLayer)
    canonical.module = SimpleNamespace(input_layernorm=identity, post_attention_layernorm=identity,
        self_attn=decoder._Attention(attention, identity), mlp=decoder._FeedForward(prepared.feed_forward, identity))
    operands = dict(metadata=None, lengths=None, schedule_storage=None, slots=mapping)
    expected = 2 * (hidden + hidden.square())
    normalized, _ = prepared(hidden, hidden.clone(), **operands)
    torch.testing.assert_close(normalized, expected)
    torch.testing.assert_close(canonical(hidden, **operands), expected)


@pytest.mark.parametrize("dtype", ["fp8", "nvfp4"])
def test_selected_blocks_reject_tree_mask_before_planning(dtype, monkeypatch):
    def unexpected_plan(*args, **kwargs):
        pytest.fail("selected blocks and a tree mask reached paged_decode.plan")

    monkeypatch.setattr(paged_decode, "plan", unexpected_plan)
    model = ModelConfig.from_dict(configuration())
    pool = ContinuationPool.for_model(model, SHARD, 2, 2, "cpu", kv_cache_dtype=dtype)
    scales = {}
    if dtype == "nvfp4":
        key, ks, value, vs = pool.nvfp4_kv_views("layer0", page_tokens=128, kv_heads=1, head_dim=128)
        scales = dict(k_scales=ks, v_scales=vs)
    else:
        key, value = pool.cache(0, "key"), pool.cache(0, "value")
    q = torch.empty((4, 16, 128), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="selected-block attention requires causal full-context GQA without sinks or tree masks"):
        PreparedPagedAttention(q, key, value, torch.tensor([[0, 1]], dtype=torch.int32),
            torch.tensor([4], dtype=torch.int32), torch.tensor([0, 4], dtype=torch.int32), torch.empty_like(q),
            selected_blocks=torch.zeros((1, 4, 16), dtype=torch.int32), tree_mask=torch.tensor([1, 3, 7, 15], dtype=torch.int32),
            mode="verify", width=4, session=None, workspace=None, name="target", **scales)


class _FakeCudaTensor(torch.Tensor):
    """CPU-backed tensor reporting ``cuda:0`` so CPU tests exercise CUDA-device paged_nvfp4 contracts."""

    @staticmethod
    def __new__(cls, data: torch.Tensor, cuda_index: int = 0):
        tensor = torch.Tensor._make_subclass(cls, data, require_grad=False)
        tensor._fake_device = torch.device("cuda", int(cuda_index))
        return tensor

    @property
    def is_cuda(self) -> bool:
        return True

    @property
    def device(self) -> torch.device:
        return self._fake_device

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}
        cuda_index = 0

        def _unwrap(value):
            nonlocal cuda_index
            if isinstance(value, _FakeCudaTensor):
                cuda_index = value._fake_device.index
                return value.as_subclass(torch.Tensor)
            if isinstance(value, tuple):
                return tuple(_unwrap(item) for item in value)
            if isinstance(value, list):
                return [_unwrap(item) for item in value]
            return value

        result = func(*tuple(_unwrap(a) for a in args), **{k: _unwrap(v) for k, v in kwargs.items()})
        if isinstance(result, torch.Tensor) and not isinstance(result, _FakeCudaTensor):
            return _FakeCudaTensor(result, cuda_index=cuda_index)
        return result


def test_sparse_prefill_binds_native_union_scratch_and_selected_blocks():
    model = ModelConfig.from_dict(configuration())
    pool = ContinuationPool.for_model(model, SHARD, 3, 4, "cpu", kv_cache_dtype="nvfp4")
    key, ks, value, vs = (_FakeCudaTensor(t) for t in pool.nvfp4_kv_views("layer0", page_tokens=128, kv_heads=1, head_dim=128))
    scratch = decoder.AttentionScratch.allocate(model, SHARD, 256, device="cpu", kv_cache_dtype=pool.kv_cache_dtype).rows(129)
    key_rows, value_rows, declaration_slots = scratch.write_rows
    assert key_rows.shape == value_rows.shape == (129, 1, 128)
    assert torch.equal(declaration_slots, torch.full((129,), -1, dtype=torch.int64))
    scratch.selected.fill_(-1)
    scratch.selected[:, -1, :2] = torch.tensor([1, 0])
    arena = ScratchArena("cpu")
    query = _FakeCudaTensor(scratch.query)
    attended = _FakeCudaTensor(scratch.attended.view_as(scratch.query))
    selected = _FakeCudaTensor(scratch.selected)
    pages = _FakeCudaTensor(torch.tensor([[3, 0]], dtype=torch.int32))
    lengths = _FakeCudaTensor(torch.tensor([129], dtype=torch.int32))
    cu = _FakeCudaTensor(torch.tensor([0, 129], dtype=torch.int32))
    reader = PreparedPagedAttention(query, key, value, pages, lengths, cu, attended,
        k_scales=ks, v_scales=vs, selected_blocks=selected,
        mode="prefill", session=_recording_session(arena), workspace=arena, name="target")
    state = PreparedPagedNVFP4(reader.plan.query, paged_nvfp4.PagedNVFP4Config(), key.device, {},
                              _FakeCudaTensor(torch.zeros(16)),
                              _FakeCudaTensor(torch.zeros((1, 16), dtype=torch.bfloat16)))
    object.__setattr__(reader.plan, "_prepared", SimpleNamespace(closed=False, state=state))
    workspace = [_FakeCudaTensor(torch.empty(spec.shape, dtype=spec.dtype)) for spec in state.scratch_specs()]
    bound = state.bind(plan=reader.plan, scratch=workspace, **reader.arguments)
    assert bound.msa_union_counts.shape[:1] == (1,)
    assert bound.msa_union_blocks.shape == bound.msa_union_masks.shape
    assert bound.q2k_indices[0, -1, :2].tolist() == [1, 0]
    with pytest.raises(ValueError, match="requires q2k_indices"):
        state.bind(plan=reader.plan, scratch=workspace, **dict(reader.arguments, q2k_indices=None))


@pytest.mark.parametrize("sparse", [False, True], ids=["dense", "sparse"])
def test_functional_nvfp4_requires_matching_selection(sparse, monkeypatch):
    from b12x.preparation import device as b12x_device
    from b12x.preparation.types import DeviceIdentity

    monkeypatch.setattr(
        b12x_device,
        "detect_device",
        lambda _dev=None: b12x_device.DetectedDevice(
            ordinal=0,
            identity=DeviceIdentity(
                vendor="nvidia",
                compute_capability=(12, 0),
                sm_count=188,
                product_name="RTX PRO 6000",
            ),
        ),
    )
    def _wrap_cuda_factory(real_fn):
        def _wrapped(*args, **kwargs):
            device = kwargs.get("device")
            if device is not None and torch.device(device).type == "cuda":
                meta_kwargs = dict(kwargs, device="meta")
                return _FakeCudaTensor(real_fn(*args, **meta_kwargs), cuda_index=torch.device(device).index or 0)
            return real_fn(*args, **kwargs)

        return _wrapped

    monkeypatch.setattr(torch, "zeros", _wrap_cuda_factory(torch.zeros))
    monkeypatch.setattr(torch, "empty", _wrap_cuda_factory(torch.empty))
    arena = ScratchArena("meta")
    session = _recording_session(arena)
    with torch.device("meta"):
        q = _FakeCudaTensor(torch.empty((4, 16, 128), dtype=torch.bfloat16))
        key, ks, value, vs = (_FakeCudaTensor(torch.empty((2, 128, 1, d), dtype=torch.uint8)) for d in (64, 8, 64, 8))
        selected = _FakeCudaTensor(torch.empty((1, 4, 16), dtype=torch.int32))
        pages = _FakeCudaTensor(torch.empty((1, 2), dtype=torch.int32))
        lengths = _FakeCudaTensor(torch.empty(1, dtype=torch.int32))
        cu = _FakeCudaTensor(torch.empty(2, dtype=torch.int32))
        out = _FakeCudaTensor(torch.empty_like(q))
        reader = PreparedPagedAttention(q, key, value, pages, lengths, cu, out,
            k_scales=ks, v_scales=vs, selected_blocks=selected if sparse else None,
            mode="prefill", session=session, workspace=arena, name="target")
        operation = reader.functional(session=session, selected_blocks=None)
        operation.bind()
        with pytest.raises(ValueError, match="functional selected blocks"):
            operation(q, selected_blocks=None if sparse else selected)
        if sparse:
            with pytest.raises(ValueError, match="functional selected blocks"):
                operation(q, selected_blocks=selected.long())
        result = operation(q, selected_blocks=selected if sparse else None)
        assert result.shape == q.shape and result.dtype == q.dtype


def test_sparse_reader_admission_rejects_unsupported_geometry_and_width():
    model = _target()
    wide = replace(model, text=dict(model.text, head_dim=256))
    with pytest.raises(ValueError, match="sparse prefill/extend"):
        bootstrap.validate_nvfp4_readers(wide, SHARD, prefill_tokens=4096, widths=(1,))
    with pytest.raises(ValueError, match="sparse decode/verify for width=17"):
        bootstrap.validate_nvfp4_readers(model, SHARD, prefill_tokens=4096, widths=(1, 17, 8))


@pytest.mark.parametrize("flags", [(), ("--no-mtp",)], ids=["dspark", "plain"])
def test_checkpoint_budget_mismatch_stops_before_device_or_weight_loading(tmp_path, flags):
    (tmp_path / "config.json").write_text(json.dumps(configuration()))
    config = bootstrap.PreparationConfig(parameters=_plan("--kv-cache-dtype", "nvfp4", *flags).parameters)
    with pytest.raises(ValueError, match="KV and FP8 index page budget"):
        bootstrap.prepare_rank(tmp_path, config, rank=0, group=None, core_storage=None)
