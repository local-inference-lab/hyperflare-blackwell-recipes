# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek V4.1 per-forward-pass hoisting of row-shard steering scale gathers."""

from __future__ import annotations

from pathlib import Path
from types import MethodType, SimpleNamespace

import pytest
from safetensors.torch import save_file
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from hyperflare_recipes.recipes.deepseek41.steering import (
    SteeringSidecar,
    half_steering_scales,
    shard_steering_scale,
    steer_attention,
    steer_shared_expert,
    steering_scale_views,
)

HIDDEN = 4096
STEERED_LAYERS = 19


def _write_sidecar(path: Path, *, layers: range) -> Path:
    """Write a valid steering sidecar with unit-norm directions and near-unit row gains."""
    g = torch.Generator().manual_seed(2026)
    tensors: dict[str, torch.Tensor] = {}
    for layer in layers:
        vec = torch.randn((HIDDEN,), generator=g)
        vec = (vec / vec.norm()).to(torch.bfloat16)
        vec = (vec.float() / vec.float().norm()).to(torch.bfloat16)
        gain = torch.ones((HIDDEN,), dtype=torch.bfloat16) + 0.02 * torch.randn(
            (HIDDEN,), generator=g, dtype=torch.bfloat16
        )
        tensors[f"layers.{layer}.alpha"] = torch.tensor(0.65 + 0.005 * layer, dtype=torch.float32)
        tensors[f"layers.{layer}.direction"] = vec
        tensors[f"layers.{layer}.attn_row_gain"] = gain
    save_file(tensors, str(path))
    return path


def _load_layers(tmp_path: Path, name: str, count: int = STEERED_LAYERS) -> list:
    """Load ``count`` steering constants through the validated sidecar loader."""
    path = _write_sidecar(tmp_path / name, layers=range(count))
    return list(SteeringSidecar.load(path, torch.device("cpu"), hidden_size=HIDDEN).layers.values())


def _token_scale(tokens: int, generator: torch.Generator) -> torch.Tensor:
    """Per-token FP32 scales; every seventh row is ``+0.0`` and the row after it ``-0.0``."""
    scale = torch.rand((tokens, 1), generator=generator, dtype=torch.float32)
    scale[0::7] = 0.0
    scale[1::7] = -0.0
    return scale


def _zero_rows(rows: torch.Tensor) -> list[int]:
    """Positions within ``rows`` whose token carries an exact-zero scale."""
    return [position for position, row in enumerate(rows.tolist()) if row % 7 in (0, 1)]


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    """Signed-integer view of a tensor's stored bits."""
    return tensor.contiguous().view(torch.int16 if tensor.dtype == torch.bfloat16 else torch.int32)


class _ScaleOps(TorchDispatchMode):
    """Counts index_select and slice dispatches whose first operand is one tensor."""

    def __init__(self, source: torch.Tensor, *, shard_rows: torch.Tensor | None = None) -> None:
        super().__init__()
        self.source = source
        self.shard_rows = shard_rows
        self.shard_gathers = 0
        self.index_select = 0
        self.slice = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        args = tuple(args)
        if args and args[0] is self.source:
            if func is torch.ops.aten.index_select.default:
                self.index_select += 1
                if args[2] is self.shard_rows:
                    self.shard_gathers += 1
            elif func is torch.ops.aten.slice.Tensor:
                self.slice += 1
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("strided", [False, True], ids=["contiguous", "strided"])
@torch.no_grad()
def test_shard_scale_gather_is_bit_identical_to_per_layer_gather(strided):
    generator = torch.Generator().manual_seed(7)
    base = _token_scale(48, generator)
    token_scale = torch.cat((base, -base), dim=1)[:, :1] if strided else base
    rows_a, rows_b = torch.arange(4, 12), torch.arange(24, 32)
    views = steering_scale_views(token_scale, dma_rows=(rows_a, rows_b), roce_rows=None)
    for rows, gathered in ((rows_a, views.scale_a), (rows_b, views.scale_b)):
        hoisted = shard_steering_scale(views, token_scale, rows)
        assert hoisted is gathered
        assert torch.equal(_bits(hoisted), _bits(torch.index_select(token_scale, 0, rows)))
    # Row 8 carries -0.0: the sign bit survives the gather instead of being normalized away.
    assert _bits(views.scale_a)[4, 0].item() == _bits(token_scale)[8, 0].item() == -2147483648


@torch.no_grad()
def test_steering_outputs_match_bit_for_bit_with_hoisted_scales(tmp_path):
    layer = _load_layers(tmp_path, "one.safetensors", count=1)[0]
    generator = torch.Generator().manual_seed(77)
    token_scale = _token_scale(32, generator)
    rows = torch.arange(16, 24)
    attention = torch.randn((rows.numel(), HIDDEN), generator=generator, dtype=torch.bfloat16)
    zero_rows = _zero_rows(rows)
    assert zero_rows == [5, 6]  # row 21 carries +0.0 and row 22 carries -0.0
    # A zero-scale row keeps a signed zero and a NaN payload byte-identical.
    attention[zero_rows[0], :3] = torch.tensor([0x8000, 0x7FC1, 0x0000], dtype=torch.uint16).view(torch.bfloat16)
    views = steering_scale_views(token_scale, dma_rows=(rows, None), roce_rows=None)
    hoisted_scale = shard_steering_scale(views, token_scale, rows)
    per_layer_scale = torch.index_select(token_scale, 0, rows)
    assert _bits(hoisted_scale)[zero_rows[1], 0].item() == -2147483648

    for steer in (steer_attention, steer_shared_expert):
        hoisted = steer(attention, layer, hoisted_scale)
        per_layer = steer(attention, layer, per_layer_scale)
        assert torch.equal(_bits(hoisted), _bits(per_layer))
        for row in zero_rows:
            assert torch.equal(_bits(hoisted[row]), _bits(attention[row]))


@pytest.mark.parametrize(
    "mismatch", ["no views", "other source", "other rows", "dtype", "shape", "device"]
)
@torch.no_grad()
def test_shard_scale_falls_back_to_per_layer_gather_on_mismatch(mismatch):
    generator = torch.Generator().manual_seed(13)
    token_scale = _token_scale(16, generator)
    rows = torch.arange(2, 6)
    views = steering_scale_views(token_scale, dma_rows=(rows, None), roce_rows=None)
    source, gather_rows = token_scale, rows
    if mismatch == "no views":
        views = None
    elif mismatch == "other source":
        source = token_scale + 0.5
    elif mismatch == "other rows":
        gather_rows = rows.clone()
    elif mismatch == "dtype":
        views = views._replace(scale_a=views.scale_a.double())
    elif mismatch == "shape":
        views = views._replace(scale_a=views.scale_a[:1])
    elif mismatch == "device":
        views = views._replace(scale_a=torch.empty_like(views.scale_a, device="meta"))

    scale = shard_steering_scale(views, source, gather_rows)

    assert torch.equal(_bits(scale), _bits(torch.index_select(source, 0, gather_rows)))
    assert scale.dtype == torch.float32 and scale.device.type == "cpu"
    if views is not None:
        assert scale is not views.scale_a


@pytest.mark.parametrize("mismatch", ["none", "other source", "other half", "split shape"])
@torch.no_grad()
def test_half_scales_share_storage_and_fall_back_on_mismatch(mismatch):
    generator = torch.Generator().manual_seed(17)
    token_scale = _token_scale(16, generator)
    views = steering_scale_views(token_scale, dma_rows=(torch.arange(2), None), roce_rows=None)
    source, half = token_scale, 8
    if mismatch == "other source":
        source = token_scale + 0.25
    elif mismatch == "other half":
        half = 4
    elif mismatch == "split shape":
        views = views._replace(half_b=views.half_b[:1])

    half_a, half_b = half_steering_scales(views, source, half)

    for split, start in ((half_a, 0), (half_b, half)):
        assert split.untyped_storage().data_ptr() == source.untyped_storage().data_ptr()
        assert split.storage_offset() == start
        assert torch.equal(_bits(split), _bits(source[start : start + split.shape[0]]))
    if mismatch == "none":
        assert half_a is views.half_a and half_b is views.half_b
    else:
        assert half_a is not views.half_a


def test_views_gather_only_requested_row_layouts():
    generator = torch.Generator().manual_seed(19)
    token_scale = _token_scale(12, generator)
    rows_a, rows_b, rows = torch.arange(2), torch.arange(7, 9), torch.arange(3)
    assert steering_scale_views(None, dma_rows=(rows_a, rows_b), roce_rows=rows) is None

    dma = steering_scale_views(token_scale, dma_rows=(rows_a, rows_b), roce_rows=None)
    assert (dma.rows, dma.scale) == (None, None)
    assert torch.equal(_bits(dma.scale_a), _bits(token_scale[rows_a]))
    assert torch.equal(_bits(dma.scale_b), _bits(token_scale[rows_b]))
    assert dma.half == 6
    assert torch.equal(_bits(dma.half_a), _bits(token_scale[:6]))
    assert torch.equal(_bits(dma.half_b), _bits(token_scale[6:]))

    # The RoCE layout hands the full scale tensor to its gathered FFN and needs no token halves.
    roce = steering_scale_views(token_scale, dma_rows=None, roce_rows=rows)
    assert (roce.rows_a, roce.scale_a, roce.rows_b, roce.scale_b) == (None, None, None, None)
    assert (roce.half_a, roce.half_b) == (None, None)
    assert torch.equal(_bits(roce.scale), _bits(token_scale[rows]))

    plain = steering_scale_views(token_scale, dma_rows=None, roce_rows=None)
    assert (plain.scale_a, plain.scale_b, plain.scale) == (None, None, None)
    assert (plain.half_a, plain.half_b) == (None, None)


@torch.no_grad()
def test_nineteen_layer_pass_gathers_each_shard_once(tmp_path):
    layers = _load_layers(tmp_path, "pass.safetensors")
    tokens, shard = 256, 64
    half = tokens // 2
    generator = torch.Generator().manual_seed(23)
    token_scale = _token_scale(tokens, generator)
    rows_a = torch.arange(half - shard, half)
    rows_b = torch.arange(tokens - shard, tokens)
    attention = torch.randn((shard, HIDDEN), generator=generator, dtype=torch.bfloat16)
    shared = torch.randn((half, HIDDEN), generator=generator, dtype=torch.bfloat16)

    def run(hoist):
        outputs, ops = [], _ScaleOps(token_scale)
        with ops:
            views = steering_scale_views(token_scale, dma_rows=(rows_a, rows_b), roce_rows=None) if hoist else None
            for layer in layers:
                scale_a = shard_steering_scale(views, token_scale, rows_a)
                scale_b = shard_steering_scale(views, token_scale, rows_b)
                half_a, half_b = half_steering_scales(views, token_scale, half)
                outputs.append(
                    (
                        steer_attention(attention, layer, scale_a),
                        steer_attention(attention, layer, scale_b),
                        steer_shared_expert(shared, layer, half_a),
                        steer_shared_expert(shared, layer, half_b),
                    )
                )
        return outputs, ops

    per_layer, before = run(hoist=False)
    hoisted, after = run(hoist=True)
    assert (before.index_select, before.slice) == (2 * STEERED_LAYERS, 2 * STEERED_LAYERS)
    assert (after.index_select, after.slice) == (2, 2)
    for expected, actual in zip(per_layer, hoisted, strict=True):
        for expected_part, actual_part in zip(expected, actual, strict=True):
            assert torch.equal(_bits(expected_part), _bits(actual_part))


class _SteeredPass:
    """Stand-in for the decoder loop: one view set per pass, then one steered projection per layer."""

    def __init__(self, layers, attention, shared, rows_a, rows_b, half):
        self.layers = layers
        self.attention = attention
        self.shared = shared
        self.rows_a, self.rows_b, self.half = rows_a, rows_b, half

    def __call__(self, token_scale):
        views = steering_scale_views(token_scale, dma_rows=(self.rows_a, self.rows_b), roce_rows=None)
        half_a, half_b = half_steering_scales(views, token_scale, self.half)
        outputs = []
        for layer in self.layers:
            outputs.append(
                (
                    steer_attention(self.attention, layer, shard_steering_scale(views, token_scale, self.rows_a)),
                    steer_shared_expert(self.shared, layer, half_a),
                    steer_shared_expert(self.shared, layer, half_b),
                )
            )
        return tuple(outputs)


@torch.no_grad()
def test_hoisted_lookups_trace_as_one_full_graph(tmp_path):
    layers = _load_layers(tmp_path, "traced.safetensors")
    tokens, shard = 64, 16
    half = tokens // 2
    generator = torch.Generator().manual_seed(41)
    rows_a = torch.arange(8, 8 + shard)
    rows_b = torch.arange(half + 8, half + 8 + shard)
    attention = torch.randn((shard, HIDDEN), generator=generator, dtype=torch.bfloat16)
    shared = torch.randn((half, HIDDEN), generator=generator, dtype=torch.bfloat16)
    eager_pass = _SteeredPass(layers, attention, shared, rows_a, rows_b, half)
    graphs = []

    def record(graph_module, example_inputs):
        graphs.append(graph_module)
        return graph_module.forward

    def unhoisted_pass(token_scale):
        return tuple(
            (
                steer_attention(attention, layer, torch.index_select(token_scale, 0, rows_a)),
                steer_shared_expert(shared, layer, token_scale[:half]),
                steer_shared_expert(shared, layer, token_scale[half:]),
            )
            for layer in layers
        )

    traced_pass = torch.compile(eager_pass, backend=record, fullgraph=True, dynamic=False)
    traced_ref = torch.compile(unhoisted_pass, backend=lambda gm, _: gm.forward, fullgraph=True, dynamic=False)
    for call in range(3):
        token_scale = _token_scale(tokens, torch.Generator().manual_seed(43 + call))
        traced = traced_pass(token_scale)
        ref_traced = traced_ref(token_scale)
        eager = eager_pass(token_scale)
        part_scales = (
            torch.index_select(token_scale, 0, rows_a)[:, 0],
            token_scale[:half, 0],
            token_scale[half:, 0],
        )
        for ref_layer, expected, actual in zip(ref_traced, eager, traced, strict=True):
            for ref_part, expected_part, actual_part, pscale in zip(
                ref_layer, expected, actual, part_scales, strict=True
            ):
                # Hoisted vs unhoisted traced paths both use fixed-row matmuls -> 0-ULP bit-exact.
                assert torch.equal(_bits(ref_part), _bits(actual_part))
                assert torch.isfinite(actual_part).all()
                zero_rows = pscale == 0.0
                if zero_rows.any():
                    assert torch.equal(_bits(expected_part[zero_rows]), _bits(actual_part[zero_rows]))
                # Eager CPU compacts active rows while traced execution uses fixed-row matmuls;
                # AVX-512 BLAS tiling differences can flip a BF16 boundary tie by at most 1 ULP.
                exp_bits = _bits(expected_part).to(torch.int32)
                act_bits = _bits(actual_part).to(torch.int32)
                assert (exp_bits - act_bits).abs().max().item() <= 1
                assert torch.equal(torch.signbit(expected_part), torch.signbit(actual_part))

    # Fresh tensor objects per call reuse the first trace, which gathers each shard rows tensor once.
    assert len(graphs) == 1
    gathers = sum(node.target == torch.index_select for node in graphs[0].graph.nodes)
    assert gathers == 2


def _prepared_decoder():
    """The decoder module, which imports the b12x backend that row-shard layers require."""
    pytest.importorskip("b12x.preparation")
    from hyperflare_recipes.recipes.deepseek41 import decoder

    return decoder


@pytest.mark.parametrize("strided", [False, True], ids=["contiguous", "strided"])
@torch.no_grad()
def test_inplace_steering_never_mutates_or_aliases_hoisted_scales(tmp_path, strided):
    layer = _load_layers(tmp_path, "inplace.safetensors", count=1)[0]
    generator = torch.Generator().manual_seed(71)
    base = _token_scale(32, generator)
    token_scale = torch.cat((base, -base), dim=1)[:, :1] if strided else base
    rows_a = torch.arange(4, 12)
    rows_b = torch.arange(20, 28)
    views = steering_scale_views(token_scale, dma_rows=(rows_a, rows_b), roce_rows=rows_a)
    scale_snapshots = {
        name: getattr(views, name).clone()
        for name in ("token_scale", "half_a", "half_b", "scale_a", "scale_b", "scale")
    }
    storage_ptrs = {
        name: getattr(views, name).untyped_storage().data_ptr() for name in ("scale_a", "scale_b", "scale")
    }

    for rows, scale in ((rows_a, views.scale_a), (rows_b, views.scale_b), (rows_a, views.scale)):
        assert not torch._C._overlaps(scale, views.token_scale)
        for steer in (steer_attention, steer_shared_expert):
            activation = torch.randn((rows.numel(), HIDDEN), generator=generator, dtype=torch.bfloat16)
            expected = steer(activation, layer, scale)
            returned = steer(activation, layer, scale, inplace=True)
            assert returned is activation
            assert not torch._C._overlaps(returned, scale)
            assert torch.equal(_bits(returned), _bits(expected))

    for name, snapshot in scale_snapshots.items():
        assert torch.equal(_bits(getattr(views, name)), _bits(snapshot))
    for name, ptr in storage_ptrs.items():
        assert getattr(views, name).untyped_storage().data_ptr() == ptr


class _PassLayer:
    """Stand-in decoder layer that records the scale arguments the decoder loop passes."""

    def __init__(self, index, *, row_shard_dma=False, row_shard_roce=False, boundary=None, steering=None):
        self.index = index
        self.has_image_mask = False
        self.row_shard_dma = row_shard_dma
        self.row_shard_roce = row_shard_roce
        self.boundary = boundary
        self.steering = steering
        self.attention = SimpleNamespace(selectors=[None])
        self.received = []

    def __call__(self, incoming, pre_mix, metadata, indices, selection, **kwargs):
        self.received.append((metadata, kwargs["token_scale"], kwargs["steer_views"]))
        return incoming, pre_mix, None, selection


class _TableRequests:
    def __call__(self, metadata):
        return None

    def commit(self, lengths, raw_history, metadata):
        pass


class _Embedding:
    def __init__(self, width):
        self.width = width

    def __call__(self, *, token_ids, num_rows):
        return torch.zeros((token_ids.numel(), self.width), dtype=torch.bfloat16)


def _pass_metadata(tokens, token_scale):
    return SimpleNamespace(
        token_ids=torch.zeros(tokens, dtype=torch.int64),
        live_counts=torch.tensor([tokens], dtype=torch.int32),
        lengths=torch.tensor([tokens], dtype=torch.int32),
        steering_scale=token_scale,
    )


def _decoder_stand_in(decoder, layers, *, decoder_start, **layout):
    """Decoder state that lets the real loop, embedding, and scale-view code run over stand-in layers."""
    stand_in = SimpleNamespace(
        weights=SimpleNamespace(config=SimpleNamespace(decoder_start=decoder_start)),
        table_requests=_TableRequests(),
        layers=list(layers),
        mode="prefill",
        embedding=_Embedding(8),
        encoder_boundary=lambda *args: None,
        encoder_only=True,
        aux_layers=(),
        engram_consumers={},
        engram_overlaps={},
        ffn_engram_overlaps={},
        engram_projects={},
        index_capture_layers=(),
        mma_pad_layouts=(),
        _mma_pads=None,
        allocate_staging=lambda device: None,
        window_metadata=lambda metadata: "indices",
        suffix_window_metadata=lambda metadata, replay_start=None: "indices",
        host_rows=None,
        vision=None,
        glue_pass2=False,
        row_shard_attention=False,
        row_shard_roce_attn=False,
        dfly2_indices=False,
        **layout,
    )
    stand_in._embed_incoming = MethodType(decoder.PreparedDecoder._embed_incoming, stand_in)
    stand_in._steering_scale_views = MethodType(decoder.PreparedDecoder._steering_scale_views, stand_in)
    if not hasattr(stand_in, "_has_shard_steering"):
        stand_in._has_shard_steering = any(
            getattr(layer, "steering", None) is not None and (layer.row_shard_dma or layer.row_shard_roce)
            for layer in stand_in.layers
        )
    return stand_in


@torch.no_grad()
def test_decoder_loop_passes_one_view_set_and_drops_it_at_decoder_boundary():
    decoder = _prepared_decoder()
    from hyperflare_recipes.recipes.deepseek41.decoder_prefill import DecoderSuffix

    tokens, world, rank, decoder_start = 16, 4, 3, 6
    half, shard = tokens // 2, tokens // world // 2
    encoder_scale = _token_scale(tokens, torch.Generator().manual_seed(47))
    rows_a = torch.arange(rank * shard, (rank + 1) * shard)
    rows_b = torch.arange(half + rank * shard, half + (rank + 1) * shard)
    # The boundary gathers four suffix rows; the third is not live and takes scale 0.0.
    suffix_live = torch.tensor([True, True, False, True])
    suffix_metadata = _pass_metadata(4, torch.zeros((4, 1)))
    suffix_metadata.positions = torch.zeros(4, dtype=torch.int64)
    suffix = DecoderSuffix(
        metadata=suffix_metadata,
        indices=torch.tensor([9, 10, 11, 4], dtype=torch.int64),
        live=suffix_live,
        replay_start=torch.zeros(1),
    )

    def boundary(incoming, pre_mix, metadata, indices, selector):
        return suffix, None, None

    layers = [
        _PassLayer(
            index,
            row_shard_dma=index < decoder_start,
            boundary=boundary if index == decoder_start else None,
            steering=SimpleNamespace() if index < decoder_start else None,
        )
        for index in range(decoder_start + 2)
    ]
    stand_in = _decoder_stand_in(
        decoder,
        layers,
        decoder_start=decoder_start,
        row_shard_dma=True,
        row_shard_roce=False,
        shard_host_rows=False,
        shard_rows_a=rows_a,
        shard_rows_b=rows_b,
        shard_tokens=shard,
        half_tokens=half,
    )
    ops = _ScaleOps(encoder_scale)
    with ops:
        decoder.PreparedDecoder.__call__(stand_in, _pass_metadata(tokens, encoder_scale))

    views = [layer.received[0][2] for layer in layers[:decoder_start]]
    assert len({id(view) for view in views}) == 1
    assert views[0].token_scale is encoder_scale
    assert torch.equal(_bits(views[0].scale_a), _bits(encoder_scale[rows_a]))
    assert torch.equal(_bits(views[0].scale_b), _bits(encoder_scale[rows_b]))
    assert ops.index_select == 2
    for layer in layers[decoder_start:]:
        metadata, token_scale, view = layer.received[0]
        assert metadata is suffix_metadata and view is None
        assert torch.equal(
            _bits(token_scale), _bits(torch.where(suffix_live[:, None], encoder_scale[suffix.indices], 0.0))
        )


@torch.no_grad()
def test_decoder_loop_gathers_roce_shard_once_per_pass():
    decoder = _prepared_decoder()
    tokens, world, rank = 16, 4, 3
    shard = tokens // world
    token_scale = _token_scale(tokens, torch.Generator().manual_seed(53))
    rows = torch.arange(rank * shard, (rank + 1) * shard)
    layers = [_PassLayer(index, row_shard_roce=True, steering=SimpleNamespace()) for index in range(5)]
    stand_in = _decoder_stand_in(
        decoder,
        layers,
        decoder_start=len(layers),
        row_shard_dma=False,
        row_shard_roce=True,
        shard_host_rows=False,
        shard_rows=rows,
        shard_tokens=shard,
    )
    ops = _ScaleOps(token_scale)
    with ops:
        decoder.PreparedDecoder.__call__(stand_in, _pass_metadata(tokens, token_scale))

    views = [layer.received[0][2] for layer in layers]
    assert len({id(view) for view in views}) == 1
    assert views[0].rows is rows
    assert torch.equal(_bits(views[0].scale), _bits(token_scale[rows]))
    assert ops.index_select == 1


def test_decoder_loop_without_scales_passes_no_views():
    decoder = _prepared_decoder()
    layers = [_PassLayer(0, row_shard_dma=True)]
    stand_in = _decoder_stand_in(
        decoder,
        layers,
        decoder_start=1,
        row_shard_dma=True,
        row_shard_roce=False,
        shard_host_rows=False,
        shard_rows_a=torch.arange(2),
        shard_rows_b=torch.arange(10, 12),
        shard_tokens=2,
        half_tokens=8,
    )
    decoder.PreparedDecoder.__call__(stand_in, _pass_metadata(16, None))
    assert [(scale, view) for _, scale, view in layers[0].received] == [(None, None)]

    # A steering-enabled decoder still rejects a pass that carries no per-token scales.
    stand_in.weights.steering = SimpleNamespace()
    with pytest.raises(ValueError, match="requires per-token scale metadata"):
        decoder.PreparedDecoder.__call__(stand_in, _pass_metadata(16, None))


@pytest.mark.parametrize("mode", ["dma", "roce"])
@torch.no_grad()
def test_decoder_loop_skips_shard_gathers_when_only_suffix_steers(mode):
    decoder = _prepared_decoder()
    from hyperflare_recipes.recipes.deepseek41.decoder_prefill import DecoderSuffix

    tokens, world, rank, decoder_start = 16, 4, 3, 4
    half, shard = tokens // 2, tokens // world // 2
    encoder_scale = _token_scale(tokens, torch.Generator().manual_seed(61))
    suffix_live = torch.tensor([True, False, True, True])
    suffix_metadata = _pass_metadata(4, torch.zeros((4, 1)))
    suffix_metadata.positions = torch.zeros(4, dtype=torch.int64)
    suffix = DecoderSuffix(
        metadata=suffix_metadata,
        indices=torch.tensor([9, 10, 11, 4], dtype=torch.int64),
        live=suffix_live,
        replay_start=torch.zeros(1),
    )
    layers = [
        _PassLayer(
            index,
            row_shard_dma=(mode == "dma" and index < decoder_start),
            row_shard_roce=(mode == "roce" and index < decoder_start),
            boundary=(lambda *a: (suffix, None, None)) if index == decoder_start else None,
            steering=SimpleNamespace() if index >= decoder_start else None,
        )
        for index in range(decoder_start + 2)
    ]
    extra = (
        dict(
            row_shard_dma=True,
            row_shard_roce=False,
            shard_rows_a=torch.arange(rank * shard, (rank + 1) * shard),
            shard_rows_b=torch.arange(half + rank * shard, half + (rank + 1) * shard),
            shard_tokens=shard,
            half_tokens=half,
        )
        if mode == "dma"
        else dict(
            row_shard_dma=False,
            row_shard_roce=True,
            shard_rows=torch.arange(rank * (tokens // world), (rank + 1) * (tokens // world)),
            shard_tokens=tokens // world,
        )
    )
    stand_in = _decoder_stand_in(decoder, layers, decoder_start=decoder_start, shard_host_rows=False, **extra)
    stand_in.weights.steering = SimpleNamespace()
    assert stand_in._has_shard_steering is False
    ops = _ScaleOps(encoder_scale)
    with ops:
        decoder.PreparedDecoder.__call__(stand_in, _pass_metadata(tokens, encoder_scale))
    assert ops.index_select == 0
    assert all(layer.received[0][2] is None for layer in layers[:decoder_start])
    for layer in layers[decoder_start:]:
        metadata, token_scale, view = layer.received[0]
        assert metadata is suffix_metadata and view is None
        assert torch.equal(
            _bits(token_scale), _bits(torch.where(suffix_live[:, None], encoder_scale[suffix.indices], 0.0))
        )


class _FixedCollective:
    """Pending collective whose gathered output is a fresh copy of one fixed tensor."""

    def __init__(self, output):
        self._output = output

    def start(self, source, *, dependencies=(), copy_input=False, anchors=(), **kwargs):
        return SimpleNamespace(output=self._output.clone())

    def finish(self, pending, dependency, *args, **kwargs):
        return pending.output


def _dma_layer_stand_in(steering, config, *, tokens, shard, rows_a, rows_b, raw_a, raw_b):
    """Row-shard DMA layer whose collectives return fixed tensors and whose FFN inputs are recorded.

    ``config`` selects the attention branch through ``row_shard_attention``, ``p2p_kv_gather``, and
    ``pipelined_attn``. ``steered_attention`` holds the attention outputs handed to the FFN half
    norms in half order and ``ffn_scales`` the half scales handed to the gathered FFN.
    """
    half, hidden = tokens // 2, raw_a.shape[1]

    def zeros(*shape):
        return torch.zeros(shape, dtype=torch.bfloat16)

    def record_ffn(attended, residual, post, comb, *, pre_mix=None, pre_out=None, **kwargs):
        steered_attention.append(attended)
        return residual, post, comb, attended

    def record_gathered(values, meta, *, token_scale=None, **kwargs):
        ffn_scales.append(token_scale)
        return zeros(values.shape[0], hidden), None

    steered_attention, ffn_scales = [], []
    attention = SimpleNamespace(
        mode="decode",
        global_kv=None,
        index_side=None,
        init_window_cache=lambda metadata, device: None,
        commit=lambda *args, **kwargs: None,
        run_shard_qkv_q=lambda norm, **kwargs: (norm, norm, None),
        run_shard_mla_wo=lambda q, wv, *args, half_idx=0, **kwargs: raw_a if half_idx == 0 else raw_b,
        run_half=lambda source, *args, half_idx=0, **kwargs: (raw_a if half_idx == 0 else raw_b).clone(),
        run_shard_mla_wo_source=lambda q, kv, iq, iw, metadata, selection, **kwargs: (
            raw_a if kwargs.get("half_idx") == 0 else raw_b,
            None,
        ),
        run_shard_mla_wo_local=lambda norm, *args, **kwargs: (norm, zeros(shard, 512), None, None, None),
    )
    return SimpleNamespace(
        steered_attention=steered_attention,
        ffn_scales=ffn_scales,
        attention=attention,
        shard_tokens=shard,
        half_tokens=half,
        steering=steering,
        incoming_post=None,
        engram=None,
        has_image_mask=False,
        shard_rows_a=rows_a,
        shard_rows_b=rows_b,
        shard_offset_a=rows_a[:1].to(torch.int32),
        shard_offset_b=rows_b[:1].to(torch.int32),
        ffn_packed_gather=True,
        row_shard_attention=config.get("row_shard_attention", True),
        pipelined_attn=config.get("pipelined_attn", "full"),
        pipelined_attn_hc=False,
        p2p_kv_gather=config.get("p2p_kv_gather", False),
        defer_mlp_b=False,
        post=None,
        experts=None,
        attention_hc=lambda source, *args, pre_mix=None, pre_out=None, **kwargs: (source, source, source, source),
        _prepare_attn_shard=lambda values: values,
        _unpack_attn_gathered=lambda packed: (packed, None),
        ffn_hc=record_ffn,
        _run_ffn_gathered=record_gathered,
        _gather_kv_shard=lambda gather, kv_shard, dependencies=(): zeros(half, kv_shard.shape[1]),
        kv_gather_0=lambda send, dependencies=(): zeros(half, 512),
        kv_gather_1=lambda send, dependencies=(): zeros(half, 512),
        _prepare_ffn_shard=lambda norm, mask, valid: norm,
        cr_kv_gather_0=_FixedCollective(zeros(half, 512)),
        cr_kv_gather_1=_FixedCollective(zeros(half, 512)),
        cr_attn_gather_0=_FixedCollective(zeros(half, hidden)),
        cr_attn_gather_1=_FixedCollective(zeros(half, hidden)),
        cr_att_0=_FixedCollective(raw_a),
        cr_att_1=_FixedCollective(raw_b),
        cr_ffn_packed_0=_FixedCollective(zeros(half, hidden)),
        cr_ffn_packed_1=_FixedCollective(zeros(half, hidden)),
        cr_mlp_0=_FixedCollective(zeros(shard, hidden)),
        cr_mlp_1=_FixedCollective(zeros(shard, hidden)),
        **_dma_layer_policy(tokens, shard, rows_a),
    )


def _dma_layer_policy(tokens, shard, rows_a):
    """Attributes ``PreparedLayer.__init__`` derives from the prefill policy, with every flag disabled."""
    return dict(
        wg_decouple_wob=False,
        engram_overlap_cr_mlp1=False,
        dsa_r2_hoist_kva=False,
        defer_mhc_join_max_m=18,
        overlap_engram_lookup=False,
        decouple_engram_dma=False,
        packed_stream_engram_wg=False,
        decollide_engram1_mlp0=False,
        pace_engram_cr_mlp1=0,
        fix_l14_engram_overlap=False,
        decollide_l0_qb_h2d=False,
        hide_wob_before_qb=False,
        has_dsa_indexer=False,
        decollide_wob_unpack=False,
        defer_l0_engram_blk0=False,
        _rs_supports_p2p_done_event=False,
        overlap_l1_engram_w4a8=False,
        hoist_kv_engram_dma=False,
        next_is_engram=False,
        defer_engram_qb_woa=False,
        engram_early_kconcat_prefetch=False,
        engram_dma_opt=False,
        engram_prefetch_blk0_mode_val=0,
        defer_qb_half_b=False,
        hide_wob_8k_opt=False,
        hide_wob_max_h=0,
        defer_ffna_behind_kvb=False,
        comp_early_kva=False,
        comp_early_kva_overlap=False,
        comp_pre_qb_half_b=False,
        pace_comp_crmlp=False,
        defer_cr_mlp1_enabled=False,
        defer_cr_mlp1_include_compressors=False,
        phased_wg_l1_19=False,
        early_woa_ffnb=False,
        early_woa_ffnb_nonrep=False,
        split_wo_wait=False,
        l0_decouple_qb=False,
        l0_decouple_h2d_wob=False,
        l0_early_woa=False,
        fix_l13_engram0_hide=False,
        direct_dst_ffn_ag_opt=False,
        ffn_direct_dst_ag=False,
        fused_post_engram_halfa=False,
        engram_low_prio_mode="",
        rank_row_splits=(shard,),
        rank_row_offsets=(int(rows_a[0]),),
        max_shard_tokens=shard,
        is_asym_row_shard=False,
        world_size=tokens // 2 // shard,
        tokens=tokens,
        index=0,
        kv_split_gather=False,
        prefill_async_csf_decode=False,
        prefill_shared_preinit_scatter=False,
        concurrent_shared=None,
        kv_uses_separate_dma=False,
    )


_DMA_BRANCHES = {
    "pipelined_attn=full": {},
    "pipelined_attn=full,row_shard_attention=False": {"row_shard_attention": False},
    "p2p_kv_gather": {"p2p_kv_gather": True},
    "pipelined_attn=mla_wo": {"pipelined_attn": "mla_wo"},
    "pipelined_attn=mla_wo,p2p_kv_gather": {"pipelined_attn": "mla_wo", "p2p_kv_gather": True},
}


@pytest.mark.parametrize("entry", ["_run_row_shard_dma", "__call__"])
@pytest.mark.parametrize("branch", sorted(_DMA_BRANCHES))
@torch.no_grad()
def test_row_shard_dma_layer_steering_matches_per_layer_path(tmp_path, branch, entry):
    decoder = _prepared_decoder()
    PreparedLayer = decoder.PreparedLayer
    steerings = _load_layers(tmp_path, "dma.safetensors")
    steerings.insert(10, None)  # one unsteered layer among the steered ones
    tokens, world, rank = 16, 4, 3
    half, shard = tokens // 2, tokens // world // 2
    generator = torch.Generator().manual_seed(59)
    token_scale = _token_scale(tokens, generator)
    raw_a = torch.randn((shard, HIDDEN), generator=generator, dtype=torch.bfloat16)
    raw_b = torch.randn((shard, HIDDEN), generator=generator, dtype=torch.bfloat16)
    # Shard A holds row 7 (+0.0); shard B holds rows 14 (+0.0) and 15 (-0.0). Zero-scale rows keep a
    # signed zero and a NaN payload byte-identical.
    raw_a[1, 0] = -0.0
    raw_b[0, 0] = torch.tensor([0x7FC1], dtype=torch.uint16).view(torch.bfloat16)
    raw_b[1, 1] = -0.0
    original_a, original_b = raw_a.clone(), raw_b.clone()
    rows_a = torch.arange(rank * shard, (rank + 1) * shard)
    rows_b = torch.arange(half + rank * shard, half + (rank + 1) * shard)
    args = (
        (torch.zeros((shard, HIDDEN), dtype=torch.bfloat16),) * 2,
        (torch.zeros((shard, 4), dtype=torch.float32),) * 2,
        _pass_metadata(tokens, token_scale),
        None,
        None,
    )

    def run(hoist):
        runs, ops = [], _ScaleOps(token_scale)
        with ops:
            views = steering_scale_views(token_scale, dma_rows=(rows_a, rows_b), roce_rows=None) if hoist else None
            for steering in steerings:
                layer = _dma_layer_stand_in(
                    steering,
                    _DMA_BRANCHES[branch],
                    tokens=tokens,
                    shard=shard,
                    rows_a=rows_a,
                    rows_b=rows_b,
                    raw_a=raw_a,
                    raw_b=raw_b,
                )
                if entry == "__call__":
                    layer.row_shard_dma = True
                    layer._run_row_shard_dma = MethodType(PreparedLayer._run_row_shard_dma, layer)
                    PreparedLayer.__call__(layer, *args, token_scale=token_scale, steer_views=views)
                else:
                    PreparedLayer._run_row_shard_dma(layer, *args, token_scale=token_scale, steer_views=views)
                runs.append((layer.steered_attention, layer.ffn_scales))
        return runs, ops

    per_layer, before = run(hoist=False)
    hoisted, after = run(hoist=True)
    assert torch.equal(_bits(raw_a), _bits(original_a))
    assert torch.equal(_bits(raw_b), _bits(original_b))
    assert (before.index_select, before.slice) == (2 * STEERED_LAYERS, 2 * len(steerings))
    assert (after.index_select, after.slice) == (2, 2)
    for steering, (expected, actual) in zip(steerings, zip(per_layer, hoisted), strict=True):
        expected_attention, expected_scales = expected
        actual_attention, actual_scales = actual
        for half_index, (raw, rows) in enumerate(((raw_a, rows_a), (raw_b, rows_b))):
            reference = raw if steering is None else steer_attention(raw, steering, token_scale[rows])
            for attention in (expected_attention[half_index], actual_attention[half_index]):
                assert torch.equal(_bits(attention), _bits(reference))
            for row in _zero_rows(rows):
                assert torch.equal(_bits(actual_attention[half_index][row]), _bits(raw[row]))
            window = slice(half_index * half, (half_index + 1) * half)
            assert torch.equal(_bits(expected_scales[half_index]), _bits(token_scale[window]))
            assert torch.equal(_bits(actual_scales[half_index]), _bits(expected_scales[half_index]))


class _ResidualShared:
    """Shared-expert projection that records whether a residual epilogue was requested."""

    supports_residual = True

    def __init__(self, output):
        self._output = output
        self.saw_residual = False

    def __call__(self, values, *, encoded_bases=None, residual=None):
        if residual is not None:
            self.saw_residual = True
            return self._output + residual
        return self._output


def _roce_layer_stand_in(prepared_layer, steering, *, shard, rows, raw_attention, routed, shared_output):
    """RoCE row-shard layer with fixed attention, routed, and shared-expert outputs.

    ``steered["attention"]`` holds the steered attention output handed to the FFN norm and
    ``steered["partial"]`` the routed plus steered shared-expert rows handed to the reduce-scatter.
    """
    steered = {"attention": [], "partial": []}
    stand_in = SimpleNamespace(
        steered=steered,
        shared=_ResidualShared(shared_output),
        shard_tokens=shard,
        steering=steering,
        engram=None,
        has_image_mask=False,
        shard_rows=rows,
        shard_offset=rows[:1].to(torch.int32),
        post=None,
        ffn_packed_gather=False,
        ffn_quantizer_plan=None,
        experts=lambda values, *args, **kwargs: routed,
        attention_hc=lambda source, *, pre_mix=None, pre_out=None: (source, source, source, source),
        attn_gather=lambda values: values,
        attention=lambda norm, *args, **kwargs: (raw_attention, (), None),
        attention_reduce=lambda values: values,
        ffn_hc=lambda attended, r, p, c, *, pre_mix=None, pre_out=None: (
            steered["attention"].append(attended) or (r, p, c, attended)
        ),
        _prepare_ffn_shard=lambda norm, mask, valid: (norm, norm),
        ffn_vals_gather=lambda values: torch.cat([values, values], dim=0),
        ffn_meta_gather=lambda values: torch.cat([values, values], dim=0),
        mlp_reduce=lambda values: (steered["partial"].append(values) or values[:shard]),
    )
    stand_in._run_ffn_gathered = lambda values, meta, *, token_scale=None: prepared_layer._run_ffn_gathered(
        stand_in, values, meta, token_scale=token_scale
    )
    return stand_in


@pytest.mark.parametrize("row_shard_attn", [True, False], ids=["row_shard_attn=True", "row_shard_attn=False"])
@torch.no_grad()
def test_row_shard_roce_layer_steering_matches_per_layer_path(tmp_path, row_shard_attn):
    decoder = _prepared_decoder()
    PreparedLayer = decoder.PreparedLayer
    steerings = _load_layers(tmp_path, "roce.safetensors")
    tokens, world, rank = 16, 2, 1
    shard = tokens // world
    generator = torch.Generator().manual_seed(61)
    token_scale = _token_scale(tokens, generator)
    raw_attention = torch.randn((shard, HIDDEN), generator=generator, dtype=torch.bfloat16)
    routed = torch.randn((tokens, HIDDEN), generator=generator, dtype=torch.bfloat16)
    shared_output = torch.randn((tokens, HIDDEN), generator=generator, dtype=torch.bfloat16)
    # The shard holds rows 8 to 15. Row 14 carries +0.0 and row 15 carries -0.0; both keep a signed
    # zero and a NaN payload byte-identical.
    raw_attention[6, 0] = -0.0
    raw_attention[7, 1] = torch.tensor([0x7FC1], dtype=torch.uint16).view(torch.bfloat16)
    original_attention = raw_attention.clone()
    rows = torch.arange(rank * shard, (rank + 1) * shard)
    args = (
        (torch.zeros((shard, HIDDEN), dtype=torch.bfloat16),),
        torch.zeros((shard, 4), dtype=torch.float32),
        _pass_metadata(tokens, token_scale),
        None,
        None,
    )

    def run(hoist):
        runs, ops = [], _ScaleOps(token_scale, shard_rows=rows)
        with ops:
            views = steering_scale_views(token_scale, dma_rows=None, roce_rows=rows) if hoist else None
            for steering in steerings:
                layer = _roce_layer_stand_in(
                    PreparedLayer,
                    steering,
                    shard=shard,
                    rows=rows,
                    raw_attention=raw_attention,
                    routed=routed,
                    shared_output=shared_output,
                )
                layer.row_shard_attn = row_shard_attn
                PreparedLayer._run_row_shard_roce(layer, *args, steer_views=views)
                assert not layer.shared.saw_residual
                runs.append((layer.steered["attention"][0], layer.steered["partial"][0]))
        return runs, ops

    per_layer, before = run(hoist=False)
    hoisted, after = run(hoist=True)
    assert torch.equal(_bits(raw_attention), _bits(original_attention))
    # The CPU shared-expert projection also selects active rows from the full scale tensor.
    assert (before.shard_gathers, before.slice) == (STEERED_LAYERS, 0)
    assert (after.shard_gathers, after.slice) == (1, 0)
    assert before.index_select - after.index_select == STEERED_LAYERS - 1
    for steering, (expected, actual) in zip(steerings, zip(per_layer, hoisted), strict=True):
        expected_attention, expected_partial = expected
        actual_attention, actual_partial = actual
        for attention in (expected_attention, actual_attention):
            assert torch.equal(_bits(attention), _bits(steer_attention(raw_attention, steering, token_scale[rows])))
        for row in _zero_rows(rows):
            assert torch.equal(_bits(actual_attention[row]), _bits(raw_attention[row]))
        reference_partial = routed + steer_shared_expert(shared_output, steering, token_scale)
        for partial in (expected_partial, actual_partial):
            assert torch.equal(_bits(partial), _bits(reference_partial))
