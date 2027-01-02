# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU and GPU tests for opt-in bit-exact BF12 + CSR lm_head in Mistral 5."""

from __future__ import annotations

from dataclasses import dataclass
import os
from types import SimpleNamespace

import pytest
import torch

from b12x.gemm import bf12_csr_gemv
from b12x.gemm.bf12_csr_gemv import unpack_bf12_csr_weight
from ignition.preparation.rebuild_manifest import declare_weights, declared_views
from ignition.preparation.tuning import PreparationSession

from hyperflare_recipes.components import bf12_csr as bf12_mod
from hyperflare_recipes.components.bf12_csr import (
    BF12CSRLinearWeight,
    BF12CSRProjection,
    pack_bf12_csr_head,
)
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection


def _require_sm12x() -> torch.device:
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("requires FLARE_RUN_CUDA_TESTS=1")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for BF12 + CSR lm_head GPU tests")
    device = torch.device("cuda", 0)
    if not bf12_csr_gemv.is_supported(device):
        major, minor = torch.cuda.get_device_capability(0)
        pytest.skip(f"SM120/SM121 with CuTe-DSL required, found sm_{major}{minor}")
    return device


@pytest.mark.parametrize("world_size", [1, 2, 4])
def test_lm_head_quantization_parameters_and_planning_cpu(
    tmp_path, world_size: int
) -> None:
    """--lm-head-quantization bf12 parses, validates, reproduces, and adjusts planned weight bytes."""
    from hyperflare_recipes.recipes import ResolvedModel
    from hyperflare_recipes.recipes.mistral5.bootstrap import (
        PreparationConfig,
        _preparation_identities,
    )
    from hyperflare_recipes.recipes.mistral5.recipe import (
        LMHeadQuantizationParameters,
        Mistral5Parameters,
        RECIPE,
        _bf12_lm_head_weight_savings,
    )
    from ignition import planning
    from ignition.cli import parse_args, preparation
    from ignition.cli.config import Configuration
    from ignition.parameters import ParameterContext

    expected_savings = {
        1: 397_410_300,
        2: 196_607_996,
        4: 96_206_844,
    }[world_size]
    assert _bf12_lm_head_weight_savings(world_size) == expected_savings

    cfg_path = tmp_path / "flare.toml"
    cfg_path.write_text("", encoding="utf-8")
    configuration = Configuration.load(cfg_path)
    model = ResolvedModel(RECIPE, RECIPE.checkpoints[0])

    args_default = parse_args(["export", "nemochonk-nano"], recipes=(RECIPE,))
    params_default = preparation.resolve_parameters(model, args_default, configuration)
    assert params_default.lm_head_quantization.lm_head_quantization is None

    args_bf12 = parse_args(
        ["export", "nemochonk-nano", "--lm-head-quantization", "bf12"],
        recipes=(RECIPE,),
    )
    params_bf12 = preparation.resolve_parameters(model, args_bf12, configuration)
    assert params_bf12.lm_head_quantization.lm_head_quantization == "bf12"

    assert PreparationConfig(parameters=params_default).lm_head_quantization is None
    assert PreparationConfig(parameters=params_bf12).lm_head_quantization == "bf12"

    with pytest.raises(ValueError, match="lm_head_quantization"):
        PreparationConfig(
            parameters=Mistral5Parameters(
                lm_head_quantization=LMHeadQuantizationParameters(
                    lm_head_quantization="mxfp8"
                )
            )
        )

    devices = tuple(
        planning.Gpu(i, "NVIDIA GB10", f"GPU-{i:04d}", 128 << 30, 120 << 30, (12, 1))
        for i in range(world_size)
    )
    host = preparation.Host(devices, None)
    gpu_sel = ",".join(str(i) for i in range(world_size))
    base_plan = preparation.derive(
        configuration, model, host, gpus=gpu_sel, parameters=params_default
    )
    bf12_plan = preparation.derive(
        configuration, model, host, gpus=gpu_sel, parameters=params_bf12
    )
    assert base_plan.weights_bytes - bf12_plan.weights_bytes == expected_savings

    ctx = ParameterContext(
        recipe=RECIPE,
        checkpoint=RECIPE.checkpoints[0],
        world_size=world_size,
        root=params_bf12,
    )
    assert "--lm-head-quantization" not in params_default.reproduction_args(ctx)
    assert "--lm-head-quantization" in params_bf12.reproduction_args(ctx)
    assert "bf12" in params_bf12.reproduction_args(ctx)

    t_bf, ns_bf, id_bf = _preparation_identities(
        {"dim": 3072}, ["h0"], PreparationConfig(parameters=params_default), world_size
    )
    t_b12, ns_b12, id_b12 = _preparation_identities(
        {"dim": 3072}, ["h0"], PreparationConfig(parameters=params_bf12), world_size
    )
    assert ns_bf == {}
    assert ns_b12 == {"lm_head_quantization": "bf12"}
    assert t_bf != t_b12
    assert id_bf != id_b12


def test_bf12_csr_rejects_cpu_and_unsupported_devices_cpu(monkeypatch) -> None:
    """Public pack_bf12_csr_head, BF12CSRProjection, prepare_projection, and validate reject unsupported inputs."""
    from ignition.errors import UsageError
    from ignition.parameters import ParameterContext
    from hyperflare_recipes.components.linear import prepare_projection
    from hyperflare_recipes.recipes.mistral5.recipe import RECIPE

    cpu_w = torch.randn((16, 32), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="SM120/SM121"):
        pack_bf12_csr_head(cpu_w)

    fake_weight = BF12CSRLinearWeight(
        packed_dense=torch.zeros((1, 1, 3072), dtype=torch.uint8),
        csr_row_ptr=torch.zeros((17,), dtype=torch.int32),
        csr_col_val=torch.zeros((0,), dtype=torch.uint32),
        exp_lut=(0,) * 16,
        out_features=16,
        in_features=128,
    )
    with pytest.raises(ValueError, match="SM120/SM121"):
        BF12CSRProjection(torch.zeros((1, 128), dtype=torch.bfloat16), fake_weight, torch.zeros((1, 16), dtype=torch.bfloat16), session=SimpleNamespace(), name="lm_head")

    with pytest.raises(TypeError, match="BF12CSRLinearWeight"):
        prepare_projection(torch.zeros((1, 128), dtype=torch.bfloat16), fake_weight, torch.zeros((1, 16), dtype=torch.bfloat16), session=SimpleNamespace(), name="lm_head", workspace=None)

    monkeypatch.setattr(bf12_csr_gemv, "is_supported", lambda device: False)
    fake_cuda_tensor = SimpleNamespace(device=SimpleNamespace(type="cuda", index=0))
    with pytest.raises(ValueError, match="SM120/SM121"):
        pack_bf12_csr_head(fake_cuda_tensor)
    fake_cuda_weight = SimpleNamespace(
        packed_dense=fake_cuda_tensor,
        csr_row_ptr=fake_cuda_tensor,
        csr_col_val=fake_cuda_tensor,
        exp_lut=(0,) * 16,
        out_features=16,
        in_features=128,
        as_b12x_weight=lambda: fake_cuda_tensor,
    )
    monkeypatch.setattr(bf12_mod, "_as_b12x_weight", lambda w: fake_cuda_weight)
    with pytest.raises(ValueError, match="SM120/SM121"):
        BF12CSRProjection(fake_cuda_tensor, fake_cuda_weight, fake_cuda_tensor, session=SimpleNamespace(), name="lm_head")

    from dataclasses import replace
    from hyperflare_recipes.recipes.mistral5.recipe import LMHeadQuantizationParameters

    params_bf12 = replace(
        RECIPE.parameters,
        lm_head_quantization=LMHeadQuantizationParameters(lm_head_quantization="bf12"),
    )
    sm103_ctx = ParameterContext(
        checkpoint=RECIPE.checkpoints[0],
        world_size=1,
        gpus=(SimpleNamespace(capability=(10, 3)),),
        root=params_bf12,
    )
    with pytest.raises(UsageError, match="SM120 or SM121"):
        params_bf12.validate(sm103_ctx)
    sm120_ctx = ParameterContext(
        checkpoint=RECIPE.checkpoints[0],
        world_size=1,
        gpus=(SimpleNamespace(capability=(12, 0)),),
        root=params_bf12,
    )
    params_bf12.validate(sm120_ctx)


def test_bf12_csr_head_numeric_metadata_and_declare_weights_cuda(monkeypatch) -> None:
    """pack_bf12_csr_head records numeric metadata and exposes all tensors to declare_weights."""
    device = _require_sm12x()

    recorded_ids: list[int] = []
    monkeypatch.setattr(
        bf12_mod, "record_numeric_tensor", lambda t: recorded_ids.append(id(t))
    )

    gen = torch.Generator(device=device).manual_seed(17)
    raw = (
        torch.randn((256, 512), generator=gen, device=device, dtype=torch.float32)
        * 0.05
    ).to(torch.bfloat16)
    raw[0, 0] = torch.tensor(65504.0, dtype=torch.bfloat16, device=device)

    packed = pack_bf12_csr_head(raw)
    assert isinstance(packed, BF12CSRLinearWeight)
    assert packed.nnz > 0
    assert packed.total_bytes == (
        packed.packed_dense.nbytes + packed.csr_row_ptr.nbytes + packed.csr_col_val.nbytes
    )
    assert {
        id(packed.packed_dense),
        id(packed.csr_row_ptr),
        id(packed.csr_col_val),
    } <= set(recorded_ids)

    unpacked = unpack_bf12_csr_weight(packed.as_b12x_weight())
    assert torch.equal(unpacked.view(torch.uint16), raw.view(torch.uint16))

    @dataclass(frozen=True)
    class _Holder:
        lm_head: BF12CSRLinearWeight

    decl = declare_weights(
        {"weights": _Holder(lm_head=packed)}, components={"weights.lm_head": "lm_head"}
    )
    view_ids = {id(tensor) for _, _, tensor, _, _ in declared_views(decl)}
    assert {
        id(packed.packed_dense),
        id(packed.csr_row_ptr),
        id(packed.csr_col_val),
    } <= view_ids

    # Zero-outlier weight matrix (nnz == 0) packs and unpacks losslessly as well.
    raw_zero_nnz = torch.ones((256, 256), dtype=torch.bfloat16, device=device)
    packed_zero = pack_bf12_csr_head(raw_zero_nnz)
    assert packed_zero.nnz == 0
    assert torch.equal(
        unpack_bf12_csr_weight(packed_zero.as_b12x_weight()).view(torch.uint16),
        raw_zero_nnz.view(torch.uint16),
    )


@pytest.mark.parametrize("rows", [1, 8, 32, 64, 128, 256])
def test_bf12_csr_vocabulary_projection_parity_and_cudagraph_cuda(
    rows: int, monkeypatch
) -> None:
    """PreparedVocabularyProjection with BF12CSRLinearWeight matches BF16 FP32 logits and replays under freeze/CUDAGraph."""
    device = _require_sm12x()
    vocab_local, hidden = 4096, 3072

    gen = torch.Generator(device=device).manual_seed(100 + rows)
    raw_head = (
        torch.randn(
            (vocab_local, hidden), generator=gen, device=device, dtype=torch.float32
        )
        * 0.04
    ).to(torch.bfloat16)
    # Inject distinct realistic-scale outliers across several rows to exercise CSR accumulation.
    for r_idx, r in enumerate((0, 15, 1024, vocab_local - 1)):
        for c in range(24):
            col = (c * 17 + r_idx * 31) % hidden
            raw_head[r, col] = float(2.0 ** (4 + (c % 5))) * (
                1.0 if (c + r_idx) % 2 == 0 else -1.0
            )

    recorded_ids: list[int] = []
    monkeypatch.setattr(
        bf12_mod, "record_numeric_tensor", lambda t: recorded_ids.append(id(t))
    )
    bf12_head = pack_bf12_csr_head(raw_head)

    x_live = (
        torch.randn((rows, hidden), generator=gen, device=device, dtype=torch.float32)
        * 0.5
    ).to(torch.bfloat16)
    local_bf16 = torch.full(
        (rows, vocab_local), float("nan"), dtype=torch.float32, device=device
    )
    local_bf12 = torch.full(
        (rows, vocab_local), float("nan"), dtype=torch.float32, device=device
    )

    with PreparationSession(device=device, autotune=False) as session:
        proj_bf16 = PreparedVocabularyProjection(
            x_live,
            raw_head,
            local_bf16,
            local_bf16,
            runtime=None,
            session=session,
            coordinator=None,
            name="ref.lm_head",
            gather=False,
        )
        proj_bf12 = PreparedVocabularyProjection(
            x_live,
            bf12_head,
            local_bf12,
            local_bf12,
            runtime=None,
            session=session,
            coordinator=None,
            name="bf12.lm_head",
            gather=False,
        )
        proj_bf12_func = PreparedVocabularyProjection(
            x_live,
            bf12_head,
            torch.empty((rows, vocab_local), dtype=torch.float32, device=device),
            torch.empty((rows, vocab_local), dtype=torch.float32, device=device),
            runtime=None,
            session=session,
            coordinator=None,
            name="bf12.lm_head.func",
            gather=False,
        ).functional(session=session)
        assert isinstance(proj_bf12.projection, BF12CSRProjection)
        session.freeze()

        assert {
            id(bf12_head.packed_dense),
            id(bf12_head.csr_row_ptr),
            id(bf12_head.csr_col_val),
        } <= set(recorded_ids)

        # Eager execution parity under frozen session (no lazy kernel resolution allowed).
        local_bf16.fill_(float("nan"))
        local_bf12.fill_(float("nan"))
        out_bf16 = proj_bf16(x_live)
        out_bf12 = proj_bf12(x_live)
        out_func = proj_bf12_func(x_live)
        torch.cuda.synchronize()
        assert torch.isfinite(out_bf12).all()
        assert torch.equal(out_func, out_bf12)

        ref_fp32 = torch.mm(x_live.float(), raw_head.float().T)
        rel_vs_bf16 = ((out_bf12 - out_bf16).norm() / out_bf16.norm()).item()
        rel_vs_fp32 = ((out_bf12 - ref_fp32).norm() / ref_fp32.norm()).item()
        assert rel_vs_bf16 < 1e-5, f"M={rows}: rel_vs_bf16={rel_vs_bf16:.3e}"
        assert rel_vs_fp32 < 1e-5, f"M={rows}: rel_vs_fp32={rel_vs_fp32:.3e}"
        assert torch.equal(out_bf12.argmax(dim=-1), out_bf16.argmax(dim=-1))
        assert torch.equal(out_bf12.argmax(dim=-1), ref_fp32.argmax(dim=-1))

        # CUDAGraph capture + NaN-poisoned mutated live-input replay with zero allocations.
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            proj_bf12(x_live)

        for step in range(2):
            step_gen = torch.Generator(device=device).manual_seed(500 + rows * 10 + step)
            new_x = (
                torch.randn(
                    (rows, hidden), generator=step_gen, device=device, dtype=torch.float32
                )
                * 0.5
            ).to(torch.bfloat16)
            x_live.copy_(new_x)
            local_bf12.fill_(float("nan"))

            alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            alloc_after = torch.cuda.memory_stats(device)["allocation.all.allocated"]
            assert alloc_after == alloc_before
            assert torch.isfinite(local_bf12).all()

            ref_step = torch.mm(new_x.float(), raw_head.float().T)
            rel_step = ((local_bf12 - ref_step).norm() / ref_step.norm()).item()
            assert rel_step < 1e-5, f"M={rows} step={step}: rel={rel_step:.3e}"
            assert torch.equal(local_bf12.argmax(dim=-1), ref_step.argmax(dim=-1))


def test_bf12_csr_autotune_bf16_compile_and_release_weight_cuda() -> None:
    """BF12CSRProjection supports autotune=True, BF16 output, release_weight=True, and torch.compile."""
    device = _require_sm12x()
    vocab_local, hidden, rows = 512, 512, 16
    gen = torch.Generator(device=device).manual_seed(42)
    raw = (
        torch.randn((vocab_local, hidden), generator=gen, device=device, dtype=torch.float32)
        * 0.05
    ).to(torch.bfloat16)
    raw[0, 0] = 512.0
    packed = pack_bf12_csr_head(raw)
    x = (
        torch.randn((rows, hidden), generator=gen, device=device, dtype=torch.float32) * 0.5
    ).to(torch.bfloat16)
    out_bf16 = torch.full((rows, vocab_local), float("nan"), dtype=torch.bfloat16, device=device)
    out_fp32 = torch.full((rows, vocab_local), float("nan"), dtype=torch.float32, device=device)

    with PreparationSession(device=device, autotune=True) as session:
        proj_bf16 = BF12CSRProjection(x, packed, out_bf16, session=session, name="auto.bf16")
        proj_fp32 = BF12CSRProjection(x, packed, out_fp32, session=session, name="auto.fp32")
        proj_rel = BF12CSRProjection(
            x,
            packed,
            torch.empty((rows, vocab_local), dtype=torch.float32, device=device),
            session=session,
            name="auto.rel",
        ).functional(session=session, release_weight=True)
        session.freeze()

        ref = torch.mm(x.float(), raw.float().T)
        res_bf16 = proj_bf16(x)
        res_fp32 = proj_fp32(x)
        torch.cuda.synchronize()
        assert torch.isfinite(res_bf16).all()
        assert torch.isfinite(res_fp32).all()
        assert ((res_fp32 - ref).norm() / ref.norm()).item() < 1e-5
        assert ((res_bf16.float() - ref).norm() / ref.norm()).item() < 5e-3

        # Released weight requires explicit weight= at call time, while keeping its compilation_variant tag.
        assert proj_rel.weight is None
        assert proj_rel._b12x_weight is None
        from hyperflare_recipes.components.bf12_csr import bf12_csr_compilation_variant

        expected_tag = f"bf12.{bytes(packed.exp_lut).hex()}"
        assert bf12_csr_compilation_variant(proj_rel) == expected_tag
        assert bf12_csr_compilation_variant(SimpleNamespace(projection=proj_rel)) == expected_tag
        with pytest.raises(RuntimeError, match="released"):
            proj_rel(x)
        res_rel = proj_rel(x, weight=packed)
        torch.cuda.synchronize()
        assert torch.equal(res_rel, res_fp32)

        @torch.compile(fullgraph=True)
        def _compiled(inp: torch.Tensor) -> torch.Tensor:
            return proj_fp32(inp)

        out_fp32.fill_(float("nan"))
        res_compiled = _compiled(x)
        torch.cuda.synchronize()
        assert torch.equal(res_compiled, res_fp32)


def test_mistral5_mtp_helpers_and_weights_validation_cuda() -> None:
    """MTP lm_head device/out_features helpers and Mistral5Weights validation support BF12CSRLinearWeight."""
    from hyperflare_recipes.recipes.mistral5.mtp import (
        _lm_head_device,
        _lm_head_out_features,
    )
    from hyperflare_recipes.recipes.mistral5.weights import Mistral5Weights

    device = _require_sm12x()
    raw = (torch.randn((256, 256), device=device, dtype=torch.float32) * 0.05).to(
        torch.bfloat16
    )
    packed = pack_bf12_csr_head(raw)
    assert _lm_head_out_features(packed) == 256
    assert _lm_head_device(packed) == device

    with pytest.raises(ValueError, match="lm_head_quantization"):
        Mistral5Weights.load(None, device, lm_head_quantization="nvfp4")  # type: ignore[arg-type]


@pytest.mark.parametrize("world_size", [1, 2])
@pytest.mark.parametrize("draft_fmt", [None, "mxfp8"])
def test_mistral5_weights_load_bf12_lm_head_and_draft_head_cuda(
    monkeypatch, world_size: int, draft_fmt: str | None
) -> None:
    """Mistral5Weights.load with lm_head_quantization=bf12 loads temporary BF16, packs per-rank shard, and preserves draft_head."""
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.mistral5 import weights as wmod

    device = _require_sm12x()
    vocab_full, hidden = 512, 256
    shard = TensorParallelShard(0, world_size)
    local_vocab = vocab_full // world_size

    gen = torch.Generator(device=device).manual_seed(777 + world_size)
    expected_shard = (
        torch.randn(
            (local_vocab, hidden), generator=gen, device=device, dtype=torch.float32
        )
        * 0.05
    ).to(torch.bfloat16)
    expected_shard[0, 0] = torch.tensor(1024.0, dtype=torch.bfloat16, device=device)

    from dataclasses import dataclass

    load_lm_head_calls: list[bool] = []

    @dataclass(frozen=True)
    class _FakeMTP:
        norm: torch.Tensor
        draft_head: object | None = None

    class _FakeLoader:
        def __init__(
            self,
            manifest,
            dev,
            *,
            shard,
            include_mtp,
            host_allocator=None,
            mtp_overlay=None,
            load_mtp_indexer=True,
            progress=None,
        ):
            self.device = dev
            self.mapped_host_bytes = 0

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def load_embeddings(self):
            return torch.zeros(
                (local_vocab, hidden), dtype=torch.bfloat16, device=self.device
            )

        def load_readout(self):
            return (
                torch.zeros((1,), dtype=torch.float32, device=self.device),
                torch.ones((hidden,), dtype=torch.bfloat16, device=self.device),
            )

        def load_lm_head(self, *, temporary: bool = False):
            load_lm_head_calls.append(temporary)
            return expected_shard.clone()

        def load_tensor(self, name: str, *, temporary: bool = False):
            return torch.ones((hidden,), dtype=torch.bfloat16, device=self.device)

        def load_block(
            self,
            block_idx,
            *,
            prepare_b12x=True,
            gdp_quantization=None,
            tiered_packer=None,
            moe_layer_idx=None,
        ):
            return SimpleNamespace(block_idx=block_idx)

        def load_mtp(
            self,
            idx,
            *,
            prepare_b12x=True,
            tiered_packer=None,
            moe_layer_idx=None,
            load_indexer=True,
        ):
            return _FakeMTP(
                norm=torch.ones((hidden,), dtype=torch.bfloat16, device=self.device),
                draft_head=None,
            )

    monkeypatch.setattr(wmod, "Mistral5WeightLoader", _FakeLoader)
    fake_manifest = SimpleNamespace(
        config=SimpleNamespace(blocks=(), mtp=SimpleNamespace(num_layers=1, is_moe=False))
    )
    loaded = wmod.Mistral5Weights.load(
        fake_manifest,
        device,
        shard=shard,
        include_mtp=True,
        draft_head_quantization=draft_fmt,
        lm_head_quantization="bf12",
    )
    assert load_lm_head_calls == [True]
    assert isinstance(loaded.lm_head, BF12CSRLinearWeight)
    assert loaded.lm_head.shape == (local_vocab, hidden)
    unpacked = unpack_bf12_csr_weight(loaded.lm_head.as_b12x_weight())
    assert torch.equal(unpacked.view(torch.uint16), expected_shard.view(torch.uint16))
    assert loaded.mtp is not None
    if draft_fmt is None:
        assert loaded.mtp.draft_head is None
    else:
        assert loaded.mtp.draft_head is not None


def _assert_sorted_valid_csr(csr_row_ptr: torch.Tensor, csr_col_val: torch.Tensor, *, rows: int, cols: int) -> None:
    rp = csr_row_ptr.detach().cpu().tolist()
    cv = csr_col_val.detach().cpu().to(torch.int64).tolist()
    assert len(rp) == rows + 1
    assert rp[0] == 0
    assert rp[-1] == len(cv)
    for r in range(rows):
        lo, hi = rp[r], rp[r + 1]
        assert lo <= hi
        row_cols = [entry & 0xFFFF for entry in cv[lo:hi]]
        assert all(0 <= c < cols for c in row_cols)
        assert row_cols == sorted(set(row_cols))


@pytest.mark.parametrize("extra", [0, 1, 17, 64, 137])
def test_promote_bf12_csr_to_nnz_cpu(extra: int) -> None:
    """CPU unit test for _promote_bf12_csr_to_nnz across promotion counts and edge cases."""
    import math
    from hyperflare_recipes.components.bf12_csr import _promote_bf12_csr_to_nnz

    n, k = 32, 128
    gen = torch.Generator(device="cpu").manual_seed(123 + extra)
    weight = (torch.randn((n, k), generator=gen, dtype=torch.float32) * 0.25).to(torch.bfloat16)

    # Start with a valid packed_dense layout and 3 existing outliers across rows 0 and 5.
    packed_dense = torch.full((n // 16, k // 128, 3072), 0x22, dtype=torch.uint8)
    existing_coords = [(0, 0), (0, 7), (5, 31)]
    csr_row_ptr = torch.zeros((n + 1,), dtype=torch.int32)
    row_counts = [0] * n
    col_vals: list[int] = []
    for r, c in existing_coords:
        row_counts[r] += 1
        u16 = int(weight[r, c].view(torch.uint16).item())
        col_vals.append((u16 << 16) | c)
        tile, r_t = r // 16, r % 16
        half, grp = r_t // 8, r_t % 8
        chunk, c_c = c // 128, c % 128
        quad, lane = c_c // 32, c_c % 32
        packed_dense[tile, chunk, half * 1024 + grp * 128 + quad * 32 + lane] = 0
        exp_off = 2048 + grp * 128 + quad * 32 + half * 16 + (lane // 2)
        packed_dense[tile, chunk, exp_off] |= 0x0F if (lane & 1) == 0 else 0xF0
    running = 0
    for r in range(n):
        running += row_counts[r]
        csr_row_ptr[r + 1] = running
    csr_col_val = torch.tensor(col_vals, dtype=torch.int64).to(torch.uint32)

    local_nnz = len(existing_coords)
    target_nnz = local_nnz + extra
    new_dense, new_row_ptr, new_col_val = _promote_bf12_csr_to_nnz(
        weight, packed_dense, csr_row_ptr, csr_col_val, target_nnz
    )
    if extra == 0:
        assert new_dense is packed_dense
        assert new_row_ptr is csr_row_ptr
        assert new_col_val is csr_col_val
        return

    assert new_col_val.numel() == target_nnz
    assert int(new_row_ptr[-1].item()) == target_nnz
    _assert_sorted_valid_csr(new_row_ptr, new_col_val, rows=n, cols=k)

    # Every row gains at most ceil(extra / n) + 1 entries (lightest-row-first balance).
    new_counts = (new_row_ptr[1:] - new_row_ptr[:-1]).tolist()
    gains = [new_counts[r] - row_counts[r] for r in range(n)]
    assert sum(gains) == extra
    assert max(gains) <= math.ceil(extra / n) + 1

    # Verify every CSR entry stores the exact BF16 bits and clears its dense slot (sm=0, exp=0xF).
    promoted_set: set[tuple[int, int]] = set()
    rp = new_row_ptr.tolist()
    cv = new_col_val.to(torch.int64).tolist()
    for r in range(n):
        for entry in cv[rp[r] : rp[r + 1]]:
            c = entry & 0xFFFF
            val_u16 = (entry >> 16) & 0xFFFF
            assert val_u16 == int(weight[r, c].view(torch.uint16).item())
            promoted_set.add((r, c))
            tile, r_t = r // 16, r % 16
            half, grp = r_t // 8, r_t % 8
            chunk, c_c = c // 128, c % 128
            quad, lane = c_c // 32, c_c % 32
            assert int(new_dense[tile, chunk, half * 1024 + grp * 128 + quad * 32 + lane].item()) == 0
            exp_byte = int(new_dense[tile, chunk, 2048 + grp * 128 + quad * 32 + half * 16 + (lane // 2)].item())
            nibble = (exp_byte & 0x0F) if (lane & 1) == 0 else ((exp_byte >> 4) & 0x0F)
            assert nibble == 0x0F
    assert set(existing_coords).issubset(promoted_set)

    # Non-promoted paired nibbles remain untouched (0x2).
    for r in range(n):
        for c in range(k):
            if (r, c) in promoted_set:
                continue
            tile, r_t = r // 16, r % 16
            half, grp = r_t // 8, r_t % 8
            chunk, c_c = c // 128, c % 128
            quad, lane = c_c // 32, c_c % 32
            assert int(new_dense[tile, chunk, half * 1024 + grp * 128 + quad * 32 + lane].item()) == 0x22
            exp_byte = int(new_dense[tile, chunk, 2048 + grp * 128 + quad * 32 + half * 16 + (lane // 2)].item())
            nibble = (exp_byte & 0x0F) if (lane & 1) == 0 else ((exp_byte >> 4) & 0x0F)
            assert nibble == 0x02

    # Zero-initial-nnz promotion and overflow guard.
    zero_dense, zero_rp, zero_cv = _promote_bf12_csr_to_nnz(
        weight,
        torch.full((n // 16, k // 128, 3072), 0x22, dtype=torch.uint8),
        torch.zeros((n + 1,), dtype=torch.int32),
        torch.empty((0,), dtype=torch.uint32),
        extra,
    )
    assert int(zero_rp[-1].item()) == extra and zero_cv.numel() == extra
    _assert_sorted_valid_csr(zero_rp, zero_cv, rows=n, cols=k)
    with pytest.raises(ValueError, match="exceeds matrix size"):
        _promote_bf12_csr_to_nnz(weight, packed_dense, csr_row_ptr, csr_col_val, n * k + 1)


@pytest.mark.parametrize("extra", [0, 1, 17, 64, 137])
def test_promote_bf12_csr_to_nnz_cuda(extra: int) -> None:
    """SM12x CUDA round-trip bit-exactness, validate_csr, and GEMV parity for _promote_bf12_csr_to_nnz."""
    from b12x.gemm.bf12_csr_gemv import BF12CSRWeight, pack_bf12_csr_weight, unpack_bf12_csr_weight
    from hyperflare_recipes.components.bf12_csr import (
        BF12CSRLinearWeight,
        BF12CSRProjection,
        _promote_bf12_csr_to_nnz,
    )

    device = _require_sm12x()
    gen = torch.Generator(device=device).manual_seed(300 + extra)
    w = (torch.randn((128, 512), generator=gen, device=device, dtype=torch.float32) * 0.05).to(torch.bfloat16)
    w[0, 1] = torch.tensor(1024.0, dtype=torch.bfloat16, device=device)
    w[19, 130] = torch.tensor(-2048.0, dtype=torch.bfloat16, device=device)

    packed = pack_bf12_csr_weight(w)
    local_nnz = int(packed.csr_col_val.numel())
    target_nnz = local_nnz + extra
    new_dense, new_row_ptr, new_col_val = _promote_bf12_csr_to_nnz(
        w, packed.packed_dense, packed.csr_row_ptr, packed.csr_col_val, target_nnz
    )
    assert new_col_val.shape == (target_nnz,)
    assert int(new_row_ptr[-1].item()) == target_nnz
    _assert_sorted_valid_csr(new_row_ptr, new_col_val, rows=128, cols=512)

    promoted_b12x = BF12CSRWeight(
        packed_dense=new_dense,
        csr_row_ptr=new_row_ptr,
        csr_col_val=new_col_val,
        exp_lut=packed.exp_lut,
        out_features=packed.out_features,
        in_features=packed.in_features,
    )
    promoted_b12x.validate_csr()
    unpacked = unpack_bf12_csr_weight(promoted_b12x)
    assert torch.equal(unpacked.view(torch.uint16), w.view(torch.uint16))

    promoted = BF12CSRLinearWeight(
        packed_dense=new_dense,
        csr_row_ptr=new_row_ptr,
        csr_col_val=new_col_val,
        exp_lut=packed.exp_lut,
        out_features=packed.out_features,
        in_features=packed.in_features,
    )
    x = torch.randn((4, 512), generator=gen, device=device, dtype=torch.float32).to(torch.bfloat16)
    out = torch.full((4, 128), float("nan"), device=device, dtype=torch.float32)
    session = PreparationSession()
    proj = BF12CSRProjection(x, promoted, out, session=session, name=f"test.bf12.promote.{extra}")
    session.freeze()
    proj(x)
    ref = x.float() @ w.float().T
    cos = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item()
    max_abs = (out - ref).abs().max().item()
    assert torch.isfinite(out).all()
    assert cos > 0.99999 and max_abs < 2e-2


@pytest.mark.parametrize("use_gloo", [False, True])
def test_pack_bf12_csr_head_unify_exp_lut_across_tp_ranks(monkeypatch, use_gloo: bool) -> None:
    """unify_exp_lut=True unifies exp_lut and compilation_variant across TP ranks with distinct scales."""
    from b12x.gemm.bf12_csr_gemv import pack_bf12_csr_weight, unpack_bf12_csr_weight
    from hyperflare_recipes.components.bf12_csr import (
        BF12CSRProjection,
        bf12_csr_compilation_variant,
        pack_bf12_csr_head,
    )

    device = _require_sm12x()
    gen = torch.Generator(device=device).manual_seed(911)
    w0 = (torch.randn((256, 512), generator=gen, device=device, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    w1 = (torch.randn((256, 512), generator=gen, device=device, dtype=torch.float32) * 5e-5).to(torch.bfloat16)
    w0[3, 9] = torch.tensor(2048.0, dtype=torch.bfloat16, device=device)
    w1[11, 27] = torch.tensor(-4096.0, dtype=torch.bfloat16, device=device)

    # Independently packed ranks pick distinct exponent tables and compilation variants.
    indep0 = pack_bf12_csr_head(w0)
    indep1 = pack_bf12_csr_head(w1)
    assert indep0.exp_lut != indep1.exp_lut
    assert bf12_csr_compilation_variant(indep0) != bf12_csr_compilation_variant(indep1)

    def _exp_hist(w: torch.Tensor) -> torch.Tensor:
        u16 = w.view(torch.uint16).to(torch.int32)
        pos_zero = (u16 == 0).sum()
        exps = (u16 >> 7) & 0xFF
        h = torch.bincount(exps.reshape(-1), minlength=256).to(torch.int64)
        h[0] = h[0] - pos_zero
        return h

    combined_hist = _exp_hist(w0) + _exp_hist(w1)
    _, top_idx = torch.sort(combined_hist.cpu(), descending=True, stable=True)
    expected_lut = (*[int(v) for v in torch.sort(top_idx[:15]).values.to(torch.uint8).tolist()], 0)
    raw0 = pack_bf12_csr_weight(w0, exp_lut=expected_lut)
    raw1 = pack_bf12_csr_weight(w1, exp_lut=expected_lut)
    expected_max_nnz = max(int(raw0.csr_col_val.numel()), int(raw1.csr_col_val.numel())) + 17

    fake_group = object()
    sum_calls: list[str] = []
    max_calls: list[str] = []

    def _fake_all_reduce(tensor, op=None, group=None):
        assert group is fake_group
        if op == torch.distributed.ReduceOp.SUM:
            sum_calls.append(tensor.device.type)
            tensor.copy_(combined_hist.to(tensor.device))
        elif op == torch.distributed.ReduceOp.MAX:
            max_calls.append(tensor.device.type)
            tensor.fill_(expected_max_nnz)
        else:
            raise AssertionError(f"unexpected ReduceOp: {op}")

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda g=None: 2 if g is fake_group else 1)
    monkeypatch.setattr(torch.distributed, "get_backend", lambda g=None: "gloo" if use_gloo else "nccl")
    monkeypatch.setattr(torch.distributed, "all_reduce", _fake_all_reduce)

    unified0 = pack_bf12_csr_head(w0, group=fake_group, unify_exp_lut=True)
    unified1 = pack_bf12_csr_head(w1, group=fake_group, unify_exp_lut=True)

    expected_dev = "cpu" if use_gloo else "cuda"
    assert sum_calls == [expected_dev, expected_dev]
    assert max_calls == [expected_dev, expected_dev]
    assert unified0.exp_lut == unified1.exp_lut == expected_lut
    assert bf12_csr_compilation_variant(unified0) == bf12_csr_compilation_variant(unified1)
    assert unified0.csr_col_val.shape == unified1.csr_col_val.shape == (expected_max_nnz,)
    assert unified0.nnz == unified1.nnz == expected_max_nnz

    x = torch.randn((4, 512), generator=gen, device=device, dtype=torch.float32).to(torch.bfloat16)
    for idx, (packed_w, orig_w) in enumerate(((unified0, w0), (unified1, w1))):
        _assert_sorted_valid_csr(packed_w.csr_row_ptr, packed_w.csr_col_val, rows=256, cols=512)
        b12x_w = packed_w.as_b12x_weight()
        b12x_w.validate_csr()
        unpacked = unpack_bf12_csr_weight(b12x_w)
        assert torch.equal(unpacked.view(torch.uint16), orig_w.view(torch.uint16))
        out = torch.full((4, 256), float("nan"), device=device, dtype=torch.float32)
        session = PreparationSession()
        proj = BF12CSRProjection(x, packed_w, out, session=session, name=f"test.bf12.unified.{use_gloo}.{idx}")
        session.freeze()
        proj(x)
        ref = x.float() @ orig_w.float().T
        cos = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item()
        assert torch.isfinite(out).all() and cos > 0.99999


def test_pack_bf12_csr_head_pads_csr_col_val_across_tp_ranks(monkeypatch) -> None:
    """TP>1 packing bit-exact promotes dense entries to cross-rank max_nnz for AOT guard parity."""
    from b12x.gemm.bf12_csr_gemv import unpack_bf12_csr_weight
    from hyperflare_recipes.components.bf12_csr import (
        BF12CSRProjection,
        pack_bf12_csr_head,
    )

    device = _require_sm12x()
    gen = torch.Generator(device=device).manual_seed(77)
    w = (torch.randn((256, 512), generator=gen, device=device, dtype=torch.float32) * 0.05).to(
        torch.bfloat16
    )
    w[0, 0] = torch.tensor(1024.0, dtype=torch.bfloat16, device=device)
    w[17, 33] = torch.tensor(-2048.0, dtype=torch.bfloat16, device=device)

    unpadded = pack_bf12_csr_head(w)
    local_nnz = int(unpadded.csr_col_val.numel())
    assert local_nnz >= 2
    peer_max_nnz = local_nnz + 128

    fake_group = object()
    all_reduce_calls: list[tuple[int, object, object]] = []

    def _fake_all_reduce(tensor, op=None, group=None):
        all_reduce_calls.append((int(tensor.item()), op, group))
        tensor.fill_(peer_max_nnz)

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda g=None: 2 if g is fake_group else 1)
    monkeypatch.setattr(torch.distributed, "all_reduce", _fake_all_reduce)

    # Without an explicit group, packing never issues an ambient WORLD collective.
    unpadded_in_pg = pack_bf12_csr_head(w)
    assert all_reduce_calls == []
    assert unpadded_in_pg.csr_col_val.shape == (local_nnz,)

    padded = pack_bf12_csr_head(w, group=fake_group)
    assert all_reduce_calls == [(local_nnz, torch.distributed.ReduceOp.MAX, fake_group)]
    assert padded.csr_col_val.shape == (peer_max_nnz,)
    assert padded.nnz == peer_max_nnz
    assert int(padded.csr_row_ptr[-1].item()) == peer_max_nnz
    _assert_sorted_valid_csr(padded.csr_row_ptr, padded.csr_col_val, rows=256, cols=512)

    b12x_weight = padded.as_b12x_weight()
    b12x_weight.validate_csr()
    unpacked = unpack_bf12_csr_weight(b12x_weight)
    assert torch.equal(unpacked.view(torch.uint16), w.view(torch.uint16))

    x = torch.randn((8, 512), generator=gen, device=device, dtype=torch.float32).to(torch.bfloat16)
    out = torch.full((8, 256), float("nan"), device=device, dtype=torch.float32)
    session = PreparationSession()
    proj = BF12CSRProjection(x, padded, out, session=session, name="test.bf12.padded")
    session.freeze()
    proj(x)
    ref = x.float() @ w.float().T
    cos = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item()
    max_abs = (out - ref).abs().max().item()
    assert torch.isfinite(out).all()
    assert cos > 0.99999 and max_abs < 2e-2

    # Verify nested CoreStorage.transient() exits cleanly when all_reduce records an
    # internal side stream (matching NCCL) on the 8-byte max_nnz scalar tensor.
    from hyperflare_recipes.components.weights import transient_storage_context
    from ignition.preparation.core_storage import CoreStorage

    nccl_side_stream = torch.cuda.Stream(device=device)

    def _fake_nccl_all_reduce(tensor, op=None, group=None):
        with torch.cuda.stream(nccl_side_stream):
            tensor.fill_(peer_max_nnz)
        tensor.record_stream(nccl_side_stream)

    monkeypatch.setattr(torch.distributed, "all_reduce", _fake_nccl_all_reduce)
    storage = CoreStorage(device=device.index or 0)
    try:
        with storage:
            with transient_storage_context(storage):
                packed_in_transient = pack_bf12_csr_head(w, group=fake_group)
        assert packed_in_transient.csr_col_val.shape == (peer_max_nnz,)
        assert packed_in_transient.nnz == peer_max_nnz
        unpacked_transient = unpack_bf12_csr_weight(packed_in_transient.as_b12x_weight())
        assert torch.equal(unpacked_transient.view(torch.uint16), w.view(torch.uint16))
    finally:
        storage.close()


def test_mtp_lane_bf12_lm_head_real_checkpoint() -> None:
    """Verify real-checkpoint output.weight BF12 CSR headroom and _MTPLane BF12 execution parity."""
    import os
    from b12x.gemm.bf12_csr_gemv import unpack_bf12_csr_weight
    from hyperflare_recipes.components.bf12_csr import (
        BF12CSRProjection,
        pack_bf12_csr_head,
    )
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.mistral5.weights import inspect_mistral5_checkpoint
    from hyperflare_recipes.recipes.mistral5.mtp import MTPPool, PreparedMistral5MTP
    from hyperflare_recipes.recipes.mistral5.weights import Mistral5WeightLoader

    snap = os.environ.get("FLARE_MISTRAL5_SNAPSHOT")
    if not snap:
        pytest.skip("set FLARE_MISTRAL5_SNAPSHOT to run real-checkpoint MTP BF12 test")

    device = _require_sm12x()
    manifest = inspect_mistral5_checkpoint(snap)
    cfg = manifest.config
    with Mistral5WeightLoader(
        manifest,
        device,
        shard=TensorParallelShard(0, 1),
        prefixes=("tok_embeddings.", "output.", "mtp_"),
        include_mtp=True,
    ) as loader:
        tok_embeddings = loader.load_embeddings(temporary=True)
        raw_lm_head = loader.load_lm_head(temporary=True)
        mtp_weights = loader.load_mtp(0, prepare_b12x=True, temporary=True)

    bf12_lm_head = pack_bf12_csr_head(raw_lm_head)
    # Confirm real-checkpoint CSR outlier storage stays well inside the 4 MiB planning headroom.
    assert bf12_lm_head.csr_col_val.nbytes < (4 << 20)
    unpacked = unpack_bf12_csr_weight(bf12_lm_head.as_b12x_weight())
    assert torch.equal(unpacked.view(torch.uint16), raw_lm_head.view(torch.uint16))

    pool_bf16 = MTPPool.allocate(num_pages=4, device=device, head_dim=cfg.head_dim)
    pool_bf12 = MTPPool.allocate(num_pages=4, device=device, head_dim=cfg.head_dim)
    mtp_bf16 = PreparedMistral5MTP(
        cfg,
        mtp_weights,
        tok_embeddings,
        raw_lm_head,
        pool_bf16,
        max_batch_size=1,
        max_prefill_tokens=64,
        max_pages_per_seq=4,
    )
    mtp_bf12 = PreparedMistral5MTP(
        cfg,
        mtp_weights,
        tok_embeddings,
        bf12_lm_head,
        pool_bf12,
        max_batch_size=1,
        max_prefill_tokens=64,
        max_pages_per_seq=4,
    )
    assert isinstance(mtp_bf12._decode.lm_head_proj, BF12CSRProjection)

    gen = torch.Generator(device=device).manual_seed(2026)
    prompt_tokens = torch.tensor([1, 200, 400, 800, 1600], dtype=torch.int64, device=device)
    prompt_hiddens = (
        torch.randn((5, cfg.dim), generator=gen, device=device, dtype=torch.float32) * 0.2
    ).to(torch.bfloat16)
    page_table = torch.tensor([[0, 1]], dtype=torch.int32, device=device)

    pool_bf16.zero_()
    pool_bf12.zero_()
    mtp_bf16.absorb(prompt_tokens[1:4], prompt_hiddens[:3], page_table=page_table[0])
    mtp_bf12.absorb(prompt_tokens[1:4], prompt_hiddens[:3], page_table=page_table[0])

    positions = torch.tensor([3], dtype=torch.int64, device=device)
    out_bf16 = mtp_bf16.rollout(
        prompt_tokens[4:5],
        prompt_hiddens[3:4],
        positions=positions,
        page_table=page_table,
        depth=3,
    )
    out_bf12 = mtp_bf12.rollout(
        prompt_tokens[4:5],
        prompt_hiddens[3:4],
        positions=positions,
        page_table=page_table,
        depth=3,
    )
    assert torch.equal(out_bf12.draft_tokens, out_bf16.draft_tokens)
    assert mtp_bf16._decode.logits is not None and mtp_bf12._decode.logits is not None
    cos = torch.nn.functional.cosine_similarity(
        mtp_bf12._decode.logits[:1].float().flatten(),
        mtp_bf16._decode.logits[:1].float().flatten(),
        dim=0,
    ).item()
    assert cos > 0.9995


def test_mistral5_weights_load_bf12_isolates_transient_pool_before_blocks_cpu(
    monkeypatch,
) -> None:
    """BF12 head packing exits a nested CoreStorage.transient() pool before backbone blocks load."""
    from contextlib import contextmanager
    from types import SimpleNamespace

    from hyperflare_recipes.components import bf12_csr
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.mistral5 import weights as wmod

    events: list[str] = []

    class _FakeCoreStorage:
        @contextmanager
        def transient(self):
            events.append("transient_enter")
            try:
                yield
            finally:
                events.append("transient_exit")

    class _FakeLoader:
        def __init__(self, manifest, device, *, shard, include_mtp, host_allocator, mtp_overlay=None, load_mtp_indexer=True, progress=None):
            self.device = device
            self.mapped_host_bytes = 0

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

        def load_embeddings(self):
            return torch.zeros((4, 8), dtype=torch.bfloat16)

        def load_readout(self):
            return torch.zeros((4,), dtype=torch.bfloat16), torch.ones((8,), dtype=torch.bfloat16)

        def load_lm_head(self, *, temporary: bool = False):
            events.append(f"load_lm_head(temporary={temporary})")
            return torch.zeros((16, 8), dtype=torch.bfloat16)

        def load_tensor(self, name: str, *, temporary: bool = False):
            events.append(f"load_tensor({name},temporary={temporary})")
            return torch.ones((8,), dtype=torch.bfloat16)

        def load_block(
            self,
            block_idx,
            *,
            prepare_b12x=True,
            gdp_quantization=None,
            tiered_packer=None,
            moe_layer_idx=None,
        ):
            events.append(f"load_block({block_idx})")
            return SimpleNamespace(block_idx=block_idx)

    fake_packed = object()
    fake_draft = object()

    def _fake_pack(raw, *, group=None):
        events.append("pack_bf12")
        return fake_packed

    def _fake_quant_draft(raw, fmt, *, norm_weight=None):
        events.append(f"quant_draft({fmt})")
        return fake_draft

    fake_storage = _FakeCoreStorage()
    monkeypatch.setattr(wmod, "allocated_tensor_bytes", lambda _device: 0)
    monkeypatch.setattr(wmod, "Mistral5WeightLoader", _FakeLoader)
    monkeypatch.setattr(wmod, "_quantize_draft_head", _fake_quant_draft)
    monkeypatch.setattr(bf12_csr, "pack_bf12_csr_head", _fake_pack)

    fake_manifest = SimpleNamespace(
        config=SimpleNamespace(
            blocks=(SimpleNamespace(block_idx=0, is_moe=False),),
            mtp=SimpleNamespace(num_layers=1, is_moe=False),
        )
    )
    loaded = wmod.Mistral5Weights.load(
        fake_manifest,
        torch.device("cpu"),
        shard=TensorParallelShard(0, 1),
        include_mtp=False,
        lm_head_quantization="bf12",
        core_storage=fake_storage,
    )
    assert loaded.lm_head is fake_packed
    assert events == [
        "transient_enter",
        "load_lm_head(temporary=True)",
        "pack_bf12",
        "transient_exit",
        "transient_enter",
        "load_block(0)",
        "transient_exit",
    ]

    # With MTP + quantized draft_head, mtp_norm and draft_head quantization stay inside the
    # head transient scope and exit before backbone blocks and MTP load.
    events.clear()

    from dataclasses import dataclass

    @dataclass(frozen=True)
    class _FakeMTPBox:
        norm: torch.Tensor
        draft_head: object | None = None

    class _FakeLoaderWithMTPDC(_FakeLoader):
        def load_mtp(self, idx, *, prepare_b12x=True, tiered_packer=None, moe_layer_idx=None, load_indexer=True):
            events.append(f"load_mtp({idx})")
            return _FakeMTPBox(norm=torch.ones((8,), dtype=torch.bfloat16), draft_head=None)

    monkeypatch.setattr(wmod, "Mistral5WeightLoader", _FakeLoaderWithMTPDC)
    loaded_mtp = wmod.Mistral5Weights.load(
        fake_manifest,
        torch.device("cpu"),
        shard=TensorParallelShard(0, 1),
        include_mtp=True,
        draft_head_quantization="nvfp4",
        lm_head_quantization="bf12",
        core_storage=fake_storage,
    )
    assert loaded_mtp.lm_head is fake_packed
    assert loaded_mtp.mtp is not None and loaded_mtp.mtp.draft_head is fake_draft
    assert events == [
        "transient_enter",
        "load_lm_head(temporary=True)",
        "load_tensor(mtp_norm.weight,temporary=True)",
        "quant_draft(nvfp4)",
        "pack_bf12",
        "transient_exit",
        "transient_enter",
        "load_block(0)",
        "transient_exit",
        "transient_enter",
        "load_mtp(0)",
        "transient_exit",
    ]

    # Default BF16 path loads lm_head directly inside the same scoped transient layout.
    monkeypatch.setattr(wmod, "Mistral5WeightLoader", _FakeLoader)
    events.clear()
    wmod.Mistral5Weights.load(
        fake_manifest,
        torch.device("cpu"),
        shard=TensorParallelShard(0, 1),
        include_mtp=False,
        lm_head_quantization=None,
        core_storage=fake_storage,
    )
    assert events == [
        "transient_enter",
        "load_lm_head(temporary=False)",
        "transient_exit",
        "transient_enter",
        "load_block(0)",
        "transient_exit",
    ]


def test_bf12_csr_compilation_variant_and_shared_forwards_cpu(monkeypatch) -> None:
    """BF12 exp_lut tags isolate differing TP ranks while preserving non-BF12 variants."""
    from types import SimpleNamespace

    from b12x.gemm.bf12_csr_gemv import BF12CSRWeight
    from hyperflare_recipes.components import paged_generation, paged_resume
    from hyperflare_recipes.components.bf12_csr import (
        BF12CSRLinearWeight,
        BF12CSRProjection,
        bf12_csr_compilation_variant,
        with_bf12_csr_compilation_variant,
    )
    from hyperflare_recipes.components.prompt_logprobs import PreparedScoredPrefill

    def _make_weight(exp_lut: tuple[int, ...]) -> BF12CSRLinearWeight:
        return BF12CSRLinearWeight(
            packed_dense=torch.zeros((1, 1, 3072), dtype=torch.uint8),
            csr_row_ptr=torch.zeros((17,), dtype=torch.int32),
            csr_col_val=torch.zeros((0,), dtype=torch.uint32),
            exp_lut=exp_lut,
            out_features=16,
            in_features=128,
        )

    lut_rank0 = (108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 0)
    lut_rank3 = (109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 0)
    w_rank0 = _make_weight(lut_rank0)
    w_rank1 = _make_weight(lut_rank0)
    w_rank3 = _make_weight(lut_rank3)
    w_b12x = BF12CSRWeight(
        packed_dense=w_rank0.packed_dense,
        csr_row_ptr=w_rank0.csr_row_ptr,
        csr_col_val=w_rank0.csr_col_val,
        exp_lut=lut_rank0,
        out_features=16,
        in_features=128,
    )
    bf16_w = torch.zeros((16, 128), dtype=torch.bfloat16)

    assert bf12_csr_compilation_variant(None) is None
    assert bf12_csr_compilation_variant(bf16_w) is None
    assert bf12_csr_compilation_variant(object()) is None
    tag0 = bf12_csr_compilation_variant(w_rank0)
    tag1 = bf12_csr_compilation_variant(w_rank1)
    tag3 = bf12_csr_compilation_variant(w_rank3)
    assert tag0 == f"bf12.{bytes(lut_rank0).hex()}"
    assert tag0 == tag1
    assert tag0 == bf12_csr_compilation_variant(w_b12x)
    assert tag3 == f"bf12.{bytes(lut_rank3).hex()}"
    assert tag0 != tag3

    # Projection wrappers (BF12CSRProjection and PreparedVocabularyProjection-shaped objects) resolve identically,
    # both for object.__new__ test doubles and after functional(release_weight=True) finalizers clear weights.
    fake_bf12_proj = object.__new__(BF12CSRProjection)
    fake_bf12_proj._b12x_weight = w_b12x
    fake_bf12_proj.weight = w_rank0
    assert bf12_csr_compilation_variant(fake_bf12_proj) == tag0
    assert bf12_csr_compilation_variant(SimpleNamespace(projection=fake_bf12_proj)) == tag0

    released_proj = object.__new__(BF12CSRProjection)
    released_proj.output = None
    released_proj.output_layout = None
    released_proj.weight = w_rank0
    released_proj._b12x_weight = w_b12x
    released_proj._compilation_variant = tag0
    released_proj.functional(session=SimpleNamespace(), release_weight=True)
    assert released_proj.weight is None and released_proj._b12x_weight is None
    assert bf12_csr_compilation_variant(released_proj) == tag0
    assert bf12_csr_compilation_variant(SimpleNamespace(projection=released_proj)) == tag0

    assert with_bf12_csr_compilation_variant("sample", bf16_w) == "sample"
    assert with_bf12_csr_compilation_variant("sample", None, bf16_w) == "sample"
    assert with_bf12_csr_compilation_variant("sample", w_rank0) == f"sample.{tag0}"
    assert with_bf12_csr_compilation_variant("sample", w_rank0, w_rank3) == f"sample.{tag0}.{tag3}"

    # Verify real PreparedResume.__init__ sets distinct variants for differing exp_lut and leaves BF16 unchanged.
    class _NoopOp:
        def __init__(self, *args, **kwargs):
            self.hidden = torch.zeros((2, 128), dtype=torch.bfloat16)
            self.validation_input = torch.zeros((2,), dtype=torch.int32)
            self.validation_sum = torch.zeros((2,), dtype=torch.int32)
            self.grammar_delivery = kwargs.get("grammar_delivery") if kwargs.get("grammar_delivery") not in (None, False) else None

        def prepare(self):
            return self

        def functional(self, **kwargs):
            return self

    monkeypatch.setattr(paged_resume, "PreparedResumeState", _NoopOp)
    monkeypatch.setattr(paged_resume, "PreparedAllReduce", _NoopOp)
    monkeypatch.setattr(paged_resume, "PreparedVocabularyProjection", _NoopOp)
    monkeypatch.setattr(paged_resume, "PreparedSampling", _NoopOp)
    monkeypatch.setattr(paged_resume, "prepare_sampling_broadcast", lambda *a, **kw: None)

    def _build_resume(head_weight, *, grammar_delivery=None):
        weights = SimpleNamespace(shard=SimpleNamespace(world_size=4), head=head_weight)
        requests = SimpleNamespace(vocab_size=64, grammar_delivery=grammar_delivery)
        pool = SimpleNamespace(last_hidden=torch.zeros((2, 128), dtype=torch.bfloat16), backing=torch.zeros((1,)))
        inputs = SimpleNamespace(
            row_slot_ids=torch.zeros((2,), dtype=torch.int32),
            row_generations=torch.zeros((2,), dtype=torch.int32),
            live_rows=torch.zeros((1,), dtype=torch.int32),
            request_state_rows=torch.zeros((2,), dtype=torch.int32),
        )
        return paged_resume.PreparedResume(
            weights,
            requests,
            pool,
            inputs,
            records=object(),
            frame=object(),
            sequence=object(),
            rows=2,
            runtime=None,
            vocabulary_runtime=None,
            coordinator=None,
            session=None,
            name="resume2",
            grammar_delivery=grammar_delivery,
        )

    assert _build_resume(bf16_w).compilation_variant == "sample"
    assert _build_resume(bf16_w, grammar_delivery="mask").compilation_variant == "sample.g"
    resume_r0 = _build_resume(w_rank0)
    resume_r1 = _build_resume(w_rank1)
    resume_r3 = _build_resume(w_rank3)
    assert resume_r0.compilation_variant == f"sample.{tag0}"
    assert resume_r1.compilation_variant == resume_r0.compilation_variant
    assert resume_r3.compilation_variant == f"sample.{tag3}"
    assert resume_r0.compilation_variant != resume_r3.compilation_variant
    assert _build_resume(w_rank0, grammar_delivery="mask").compilation_variant == f"sample.g.{tag0}"

    # Verify real PreparedGeneration.__init__ and PreparedScoredPrefill propagate BF12 exp_lut tags.
    monkeypatch.setattr(paged_generation, "PreparedAllReduce", _NoopOp)
    monkeypatch.setattr(paged_generation, "PreparedSampling", _NoopOp)
    monkeypatch.setattr(paged_generation, "prepare_sampling_broadcast", lambda *a, **kw: None)

    def _build_generation(head_proj, *, sample: bool = True):
        decoder = SimpleNamespace(
            head=head_proj,
            weights=SimpleNamespace(draft=None),
            scratch=SimpleNamespace(logits=torch.zeros((2, 64), dtype=torch.float32)),
            release_outputs=lambda: None,
        )
        batch = SimpleNamespace(
            rows=2,
            validation_input=torch.zeros((2,), dtype=torch.int32),
            validation_sum=torch.zeros((2,), dtype=torch.int32),
            requests=SimpleNamespace(capacity=2, generation=torch.zeros((2,)), max_new_tokens=torch.zeros((2,)), status=torch.zeros((2,))),
            inputs=SimpleNamespace(
                row_slot_ids=torch.zeros((2,), dtype=torch.int32),
                row_generations=torch.zeros((2,), dtype=torch.int32),
                live_rows=torch.zeros((1,), dtype=torch.int32),
                sample_enabled=torch.ones((2,), dtype=torch.bool),
            ),
            functional=lambda: None,
        )
        return paged_generation.PreparedGeneration(
            decoder,
            batch,
            records=object(),
            frame=object(),
            sequence=object(),
            runtime=None,
            coordinator=None,
            session=None,
            name="gen2",
            workspace=None,
            sample=sample,
        )

    bf16_head = SimpleNamespace(projection=object(), gather=SimpleNamespace(runtime=None))
    bf12_head_r0 = SimpleNamespace(projection=fake_bf12_proj, gather=SimpleNamespace(runtime=None))
    fake_bf12_proj_r3 = object.__new__(BF12CSRProjection)
    fake_bf12_proj_r3._b12x_weight = w_rank3.as_b12x_weight()
    fake_bf12_proj_r3.weight = w_rank3
    bf12_head_r3 = SimpleNamespace(projection=fake_bf12_proj_r3, gather=SimpleNamespace(runtime=None))

    assert _build_generation(bf16_head, sample=True).compilation_variant == "sample"
    assert _build_generation(bf16_head, sample=False).compilation_variant == "record"
    gen_r0 = _build_generation(bf12_head_r0, sample=True)
    gen_r3 = _build_generation(bf12_head_r3, sample=True)
    assert gen_r0.compilation_variant == f"sample.{tag0}"
    assert gen_r3.compilation_variant == f"sample.{tag3}"
    assert gen_r0.compilation_variant != gen_r3.compilation_variant

    from hyperflare_recipes.components import prompt_logprobs

    monkeypatch.setattr(prompt_logprobs, "prepare_triton", lambda *a, **kw: lambda: None)
    scored_r0 = PreparedScoredPrefill(gen_r0, gen_r0.batch.requests, gen_r0.batch.inputs)
    scored_r3 = PreparedScoredPrefill(gen_r3, gen_r3.batch.requests, gen_r3.batch.inputs)
    assert scored_r0.compilation_variant == gen_r0.compilation_variant
    assert scored_r3.compilation_variant == gen_r3.compilation_variant

    # Explicit `is None` head lookup must never invoke bool() on head objects/tensors.
    class _NoBoolHead:
        projection = fake_bf12_proj
        gather = SimpleNamespace(runtime=None)

        def __bool__(self) -> bool:
            raise AssertionError("bool() must not be called on head")

    assert _build_generation(_NoBoolHead(), sample=True).compilation_variant == f"sample.{tag0}"


def test_bf12_csr_module_import_is_lazy_without_b12x_bf12_gemv_cpu() -> None:
    """Importing bf12_csr and shared forward components must not eagerly import b12x.gemm.bf12_csr_gemv."""
    import subprocess
    import sys

    script = """
import sys
import torch
import hyperflare_recipes.components.bf12_csr as bf12_csr
import hyperflare_recipes.components.paged_resume
import hyperflare_recipes.components.paged_generation
import hyperflare_recipes.components.causal_draft
import hyperflare_recipes.components.parallel_draft

assert not bf12_csr.is_bf12_csr_weight(torch.zeros((2, 2), dtype=torch.bfloat16))
assert bf12_csr.with_bf12_csr_compilation_variant("sample", torch.zeros((2, 2), dtype=torch.bfloat16)) == "sample"

loaded = [
    name
    for name in sys.modules
    if "bf12_csr_gemv" in name
]
assert loaded == [], f"unexpected eager bf12_csr_gemv imports: {loaded}"
"""
    subprocess.run([sys.executable, "-c", script], check=True)


class _AOTBF12ResumeLikeForward:
    def __init__(self, hidden: torch.Tensor, weight, session, name: str):
        from hyperflare_recipes.components.bf12_csr import with_bf12_csr_compilation_variant
        from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection

        self.hidden = hidden
        self.output = torch.full(
            (hidden.shape[0], weight.out_features),
            float("nan"),
            dtype=torch.float32,
            device=hidden.device,
        )
        local = torch.empty_like(self.output)
        self.projection = PreparedVocabularyProjection(
            self.hidden,
            weight,
            local,
            local,
            runtime=None,
            coordinator=None,
            session=session,
            name=name,
            gather=False,
        ).functional(session=session)
        self.compilation_variant = with_bf12_csr_compilation_variant("sample", weight)
        assert self.compilation_variant == with_bf12_csr_compilation_variant("sample", self.projection)

    def __call__(self):
        self.output.copy_(self.projection(self.hidden))
        return self.output


def test_bf12_csr_aot_forward_exp_lut_guard_and_variant_cuda() -> None:
    """Real AOT forward binding rejects cross-rank exp_lut mismatches and binds distinct variants cleanly."""
    device = _require_sm12x()
    from b12x.preparation import PreparationSession
    from hyperflare_recipes.components.bf12_csr import (
        BF12CSRLinearWeight,
        _promote_bf12_csr_to_nnz,
        pack_bf12_csr_head,
    )
    from ignition.preparation.aot import BindingMismatch, aot_forward

    gen = torch.Generator(device=device).manual_seed(2026)

    # Construct three [256, 512] BF16 weights:
    # - rank0 and rank1 share the same exponent range (same exp_lut) with different values,
    # - rank3 shifts exponent magnitudes so pack_bf12_csr_weight picks a distinct exp_lut.
    w_r0 = (torch.randn((256, 512), generator=gen, device=device, dtype=torch.float32) * 0.05).to(torch.bfloat16)
    w_r1 = (torch.randn((256, 512), generator=gen, device=device, dtype=torch.float32) * 0.05).to(torch.bfloat16)
    w_r3 = (torch.randn((256, 512), generator=gen, device=device, dtype=torch.float32) * 8.0).to(torch.bfloat16)

    p_r0 = pack_bf12_csr_head(w_r0)
    p_r1 = pack_bf12_csr_head(w_r1)
    p_r3 = pack_bf12_csr_head(w_r3)
    assert p_r0.exp_lut == p_r1.exp_lut
    assert p_r0.exp_lut != p_r3.exp_lut

    # Equalize csr_col_val shape across all three weights (mirroring TP all_reduce(MAX) promotion)
    # so only exp_lut differs between rank0 and rank3.
    max_nnz = max(p_r0.csr_col_val.numel(), p_r1.csr_col_val.numel(), p_r3.csr_col_val.numel(), 16)

    def _promote(pw: BF12CSRLinearWeight, w_orig: torch.Tensor) -> BF12CSRLinearWeight:
        packed_dense, row_ptr, col_val = _promote_bf12_csr_to_nnz(
            w_orig, pw.packed_dense, pw.csr_row_ptr, pw.csr_col_val, max_nnz
        )
        return BF12CSRLinearWeight(
            packed_dense=packed_dense,
            csr_row_ptr=row_ptr,
            csr_col_val=col_val,
            exp_lut=pw.exp_lut,
            out_features=pw.out_features,
            in_features=pw.in_features,
        )

    p_r0, p_r1, p_r3 = _promote(p_r0, w_r0), _promote(p_r1, w_r1), _promote(p_r3, w_r3)
    assert p_r0.csr_col_val.shape == p_r1.csr_col_val.shape == p_r3.csr_col_val.shape

    session = PreparationSession()
    x = torch.randn((8, 512), generator=gen, device=device, dtype=torch.float32).to(torch.bfloat16)
    fwd_r0 = _AOTBF12ResumeLikeForward(x.clone(), p_r0, session, "test.aot.r0")
    fwd_r1 = _AOTBF12ResumeLikeForward(x.clone(), p_r1, session, "test.aot.r1")
    fwd_r3 = _AOTBF12ResumeLikeForward(x.clone(), p_r3, session, "test.aot.r3")
    session.freeze()

    assert fwd_r0.compilation_variant == fwd_r1.compilation_variant
    assert fwd_r0.compilation_variant != fwd_r3.compilation_variant

    compiled_r0 = aot_forward(fwd_r0)
    compiled_r0(fwd_r0)
    compiled_r0(fwd_r1)
    torch.cuda.synchronize()
    for fwd, w_ref in ((fwd_r0, w_r0), (fwd_r1, w_r1)):
        ref = x.float() @ w_ref.float().T
        cos = torch.nn.functional.cosine_similarity(fwd.output.flatten(), ref.flatten(), dim=0).item()
        assert torch.isfinite(fwd.output).all()
        assert cos > 0.99999

    # Binding rank3 (distinct exp_lut) against rank0's compiled artifact must fail its exp_lut guard.
    with pytest.raises((BindingMismatch, RuntimeError), match="exp_lut"):
        compiled_r0(fwd_r3)

    # Compiling rank3 under its own compilation_variant binds and runs cleanly.
    compiled_r3 = aot_forward(fwd_r3)
    compiled_r3(fwd_r3)
    torch.cuda.synchronize()
    ref_r3 = x.float() @ w_r3.float().T
    cos_r3 = torch.nn.functional.cosine_similarity(fwd_r3.output.flatten(), ref_r3.flatten(), dim=0).item()
    assert torch.isfinite(fwd_r3.output).all()
    assert cos_r3 > 0.99999


@pytest.mark.parametrize("capturing", [False, True])
def test_bf12_csr_projection_validates_weight_eagerly_outside_capture_cpu(
    monkeypatch: pytest.MonkeyPatch, capturing: bool
) -> None:
    """BF12CSRProjection eagerly validates persistent CUDA weights before CUDA graph capture."""
    validated: list[str] = []

    class _FakeCudaDevice:
        type = "cuda"
        index = 0

    fake_cuda = _FakeCudaDevice()

    class _FakeTensor:
        def __init__(self, shape: tuple[int, ...], dtype: torch.dtype) -> None:
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype
            self.device = fake_cuda

        def is_contiguous(self) -> bool:
            return True

    class _FakeWeight:
        def __init__(self, *, with_validator: bool = True) -> None:
            self.packed_dense = _FakeTensor((64, 32), torch.uint8)
            self.csr_row_ptr = _FakeTensor((65,), torch.int32)
            self.csr_col_val = _FakeTensor((4,), torch.uint32)
            self.exp_lut = bytes(range(16))
            self.out_features = 64
            self.in_features = 32
            if with_validator:
                self.validate_csr = self._validate_csr

        def _validate_csr(self) -> _FakeWeight:
            validated.append("called")
            return self

    fake_weight = _FakeWeight(with_validator=True)
    legacy_weight = _FakeWeight(with_validator=False)
    source = _FakeTensor((2, 32), torch.bfloat16)
    output = _FakeTensor((2, 64), torch.bfloat16)

    class _FakePlan:
        def request(self, **_kwargs):
            return object()

    monkeypatch.setattr(bf12_mod, "_as_b12x_weight", lambda w: w)
    monkeypatch.setattr(bf12_mod, "_require_cuda_support", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(bf12_mod, "record_numeric_tensor", lambda _t: None)
    monkeypatch.setattr(bf12_mod, "declare", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    monkeypatch.setattr(bf12_csr_gemv, "query_from_call", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(bf12_csr_gemv, "plan", lambda _q: _FakePlan())

    class _FakeSession:
        pass

    BF12CSRProjection(
        source,  # type: ignore[arg-type]
        fake_weight,  # type: ignore[arg-type]
        output,  # type: ignore[arg-type]
        session=_FakeSession(),  # type: ignore[arg-type]
        name="test.bf12.eager_validate",
    )
    assert validated == ([] if capturing else ["called"])

    # Backward-compatible no-op when running against an older b12x without validate_csr.
    BF12CSRProjection(
        source,  # type: ignore[arg-type]
        legacy_weight,  # type: ignore[arg-type]
        output,  # type: ignore[arg-type]
        session=_FakeSession(),  # type: ignore[arg-type]
        name="test.bf12.legacy_noop",
    )
    assert validated == ([] if capturing else ["called"])


def test_bf12_csr_projection_capture_first_without_prior_eager_call_cuda() -> None:
    """Persistent BF12+CSR weight captures directly into a CUDA graph with no prior eager call."""
    device = _require_sm12x()
    rows, hidden, vocab_local = 4, 256, 512
    gen = torch.Generator(device=device).manual_seed(1703)
    raw_head = (
        torch.randn((vocab_local, hidden), generator=gen, device=device, dtype=torch.float32) * 0.25
    ).to(torch.bfloat16)
    x_live = (
        torch.randn((rows, hidden), generator=gen, device=device, dtype=torch.float32) * 0.5
    ).to(torch.bfloat16)

    bf12_head = pack_bf12_csr_head(raw_head)
    b12x_weight = bf12_head.as_b12x_weight()
    assert callable(getattr(b12x_weight, "validate_csr", None))

    out_live = torch.empty((rows, vocab_local), dtype=torch.float32, device=device)
    with PreparationSession(device=device, autotune=False) as session:
        proj = BF12CSRProjection(
            x_live,
            bf12_head,
            out_live,
            session=session,
            name="bf12.capture_first",
        )
        session.freeze()

        # First execution of bf12_csr_gemv happens directly inside CUDA graph capture.
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            proj(x_live)

        out_live.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.isfinite(out_live).all()

        ref_fp32 = torch.mm(x_live.float(), raw_head.float().T)
        rel_err = ((out_live - ref_fp32).norm() / ref_fp32.norm()).item()
        assert rel_err < 1e-5, f"rel_err={rel_err:.3e}"
        assert torch.equal(out_live.argmax(dim=-1), ref_fp32.argmax(dim=-1))
