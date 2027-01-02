# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Single-launch SM120/SM121 BF16 decode GEMV for the proposal vocabulary correction.

A speculative round's proposal step projects a 256-wide recurrent latent against
the folded proposal head ``[201024, 256]`` with bias once per draft depth, five
times at width six, and the depth chain cannot be fused because each depth's
recurrent state consumes the token the previous depth sampled. The projection is
bandwidth bound: one read of the folded head per depth and one source row.

b12x's prepared BF16 plan defaults to one CTA per output column with
``rows_per_tile=8, block_threads=128`` on this single-row short-inner geometry,
leaving each CTA under-utilized on both SM120 and SM121. This module provides
two Triton kernels paired with a preparation-time ``TuningContract``
(``flare.decode_gemv``):

- ``_decode_gemv`` (``"triton"``): streams ``BN`` weight columns per CTA and
  reduces over ``K`` with BF16 tensor-core ``tl.dot`` (the fixed SM120 default
  when autotuning is disabled).
- ``_decode_gemv_vec`` (``"triton_vec"``): streams contiguous ``[BN, BK]``
  weight rows along ``K`` with ``eviction_policy="evict_first"`` and reduces in
  FP32 without shared-memory staging or 16-row tensor-core padding.
- ``"torch"``: ``torch.addmm`` (cuBLASLt) zero-compile fallback.

The route is bounded to single-row (``rows == 1``), short-inner
(``256 <= K <= 512``, multiple of 128), wide-output (``16384 <= N <= 1048576``),
contiguous 16-byte-aligned BF16 projections with a contiguous 16-byte-aligned
BF16 bias on compute capabilities ``(12, 0)`` (SM120) and ``(12, 1)`` (SM121).
``DecodeGemvQuery.autotune_effort`` governs candidate enumeration: under
``effort="default"`` on SM121 for measured geometries (``K in {256, 512}``,
``N <= 201024``), the contract prunes to a four-tactic Pareto frontier (three
Triton kernels plus ``"torch"``), while ``effort="audit"``, explicit overrides,
SM120, SM103, ``device=None``, ``K=384``, and ``N > 201024`` retain the full
legal tactic set. When autotuning is disabled (``--autotune-effort off``),
SM120 keeps the fixed ``(BN=64, BK=128, num_warps=4, num_stages=3)``
``_decode_gemv`` configuration and SM121 stays on ``b12x.gemm.bf16_gemv``.
Every unbiased projection, multi-row projection, large-K head, and SM103 or
other architecture keeps ``b12x``'s plan unchanged.

All backends accumulate in FP32 and add the bias in FP32 before BF16 output
rounding, matching ``b12x``'s order. Because the reduction order differs from
``b12x``'s split-K path, outputs are numerically equivalent rather than
bit-identical; ``tests/components/test_decode_gemv_cuda.py`` bounds that
difference against both a float64 reference and ``b12x.gemm.bf16_gemv.mm``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields

import torch
import triton
import triton.language as tl

from b12x.preparation import (
    AutotuneEffort,
    CompileJob,
    FrozenMapping,
    Knob,
    MemoryRequirements,
    ParameterSpace,
    Plan,
    TuningContract,
    attach_programs,
    compile_only_launches,
    custom_plan,
    launch_triton as b12x_launch_triton,
    load_programs,
    program_cache,
)
from b12x.preparation.types import DeviceIdentity

from .native_operator import NativeConfig, _tactic, load_b12x_symbol

# Bounded to the single-row, short-inner, biased proposal vocabulary correction
# geometry on SM120 and SM121.
SUPPORTED_CAPABILITIES = frozenset({(12, 0), (12, 1)})
POINTER_ALIGNMENT = 16
MAX_ROWS = 1
WIDE_INNER = 256
MAX_INNER = 512
WIDE_COLUMNS = 1 << 14
MAX_COLUMNS = 1 << 20
TILE_COLUMNS = 64
TILE_INNER = 128
TILE_ROWS = 16
NUM_WARPS = 4
NUM_STAGES = 3

# First entry is the fixed SM120 default used when autotuning is off.
# Every tensor-core Triton schedule keeps shared memory <= 72 KiB (within the
# 99 KiB SM120/SM121 CTA limit). Streaming vectorized schedules ("triton_vec")
# use zero shared memory and filter to BK dividing query.in_features.
DEFAULT_TRITON_TACTIC = ("triton", TILE_COLUMNS, TILE_INNER, NUM_WARPS, NUM_STAGES)
TORCH_TACTIC = ("torch",)
DECODE_GEMV_TACTICS = (
    DEFAULT_TRITON_TACTIC,
    ("triton", 32, 128, 4, 3),
    ("triton", 64, 128, 4, 2),
    ("triton", 64, 128, 8, 3),
    ("triton", 128, 128, 4, 2),
    ("triton", 128, 64, 8, 3),
    ("triton_vec", 1, 256, 2),
    ("triton_vec", 4, 256, 4),
    ("triton_vec", 8, 256, 8),
    ("triton_vec", 1, 512, 1),
    ("triton_vec", 4, 512, 8),
    ("triton_vec", 8, 128, 8),
    TORCH_TACTIC,
)
_VALID_AUTOTUNE_EFFORTS = frozenset(effort.value for effort in AutotuneEffort)
_SM121_DEFAULT_MAX_OUT_FEATURES = 201024
# GB10 (SM121) effort="default" Pareto frontier for measured shapes
# K in {256, 512}, N in [16384, 201024]: 3 Triton compiles + zero-compile
# torch fallback (0.00% Cold delta vs full 11-13 tactic audit space across
# K in {256, 512}, N in {16384, 131072, 201024}). Unmeasured K=384 and
# N > 201024 retain the full legal space at effort="default".
_SM121_DEFAULT_TACTICS_BY_K = {
    256: frozenset(
        {
            DEFAULT_TRITON_TACTIC,
            ("triton_vec", 8, 128, 8),
            ("triton_vec", 8, 256, 8),
            TORCH_TACTIC,
        }
    ),
    512: frozenset(
        {
            DEFAULT_TRITON_TACTIC,
            ("triton_vec", 4, 512, 8),
            ("triton_vec", 1, 256, 2),
            TORCH_TACTIC,
        }
    ),
}


def _wide_inner_supported(inner: int, columns: int) -> bool:
    return (
        WIDE_INNER <= inner <= MAX_INNER
        and inner % TILE_INNER == 0
        and WIDE_COLUMNS <= columns <= MAX_COLUMNS
    )


def session_autotune_enabled(session) -> bool:
    """Whether ``session`` permits preparation-time autotuning (fails closed when absent)."""
    if session is None:
        return False
    autotune = getattr(session, "autotune", None)
    if isinstance(autotune, bool) and not autotune:
        return False
    for attr in ("autotune_effort", "_autotune_effort"):
        effort = getattr(session, attr, None)
        if effort is not None:
            return getattr(effort, "value", str(effort)) != "off"
    return autotune if isinstance(autotune, bool) else False


def decode_gemv_supported(
    source: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> bool:
    """Whether the single-launch SM120/SM121 decode GEMV implements this projection."""
    if bias is None:
        return False
    if any(
        tensor.dtype is not torch.bfloat16 or tensor.device.type != "cuda"
        for tensor in (source, weight, output, bias)
    ):
        return False
    if not (source.device == weight.device == output.device == bias.device):
        return False
    if torch.cuda.get_device_capability(source.device) not in SUPPORTED_CAPABILITIES:
        return False
    if any(
        not tensor.is_contiguous() or tensor.data_ptr() % POINTER_ALIGNMENT != 0
        for tensor in (source, weight, output, bias)
    ):
        return False
    if source.ndim != 2 or weight.ndim != 2 or output.ndim != 2:
        return False
    rows, inner = source.shape
    columns = output.shape[1]
    if not 1 <= rows <= MAX_ROWS:
        return False
    if not _wide_inner_supported(inner, columns):
        return False
    if weight.shape != (columns, inner) or output.shape[0] != rows:
        return False
    if bias.shape != (columns,):
        return False
    return True


def decode_gemv_route_enabled(device: torch.device, session=None) -> bool:
    """Whether ``UnquantizedProjection`` should route eligible shapes to ``flare.decode_gemv``.

    SM120 always takes the route (keeping the fixed ``DEFAULT_TRITON_TACTIC``
    under ``--autotune-effort off``). SM121 enters the route only when
    preparation-time autotuning is active so ``--autotune-effort off`` remains
    on ``b12x.gemm.bf16_gemv``.
    """
    resolved = torch.device(device)
    if resolved.type != "cuda":
        return False
    capability = torch.cuda.get_device_capability(resolved)
    if capability == (12, 0):
        return True
    if capability == (12, 1):
        return session_autotune_enabled(session)
    return False


def decode_gemv_options(
    rows: int,
    inner: int,
    columns: int,
    bias: object = None,
    *,
    bn: int = TILE_COLUMNS,
    bk: int = TILE_INNER,
    num_warps: int = NUM_WARPS,
    num_stages: int = NUM_STAGES,
) -> dict:
    """The compile-time geometry and launch schedule of one tensor-core decode GEMV."""
    return dict(
        ROWS=rows,
        K=inner,
        N=columns,
        BN=bn,
        BK=bk,
        TILE=TILE_ROWS,
        HAS_BIAS=bias is not None,
        num_warps=num_warps,
        num_stages=num_stages,
    )


def decode_gemv_vec_options(
    inner: int,
    columns: int,
    *,
    bn: int = 8,
    bk: int = 256,
    num_warps: int = 8,
) -> dict:
    """The compile-time geometry and launch schedule of one streaming vectorized decode GEMV."""
    return dict(
        K=inner,
        N=columns,
        BN=bn,
        BK=bk,
        HAS_BIAS=True,
        num_warps=num_warps,
    )


def decode_gemv_grid(columns: int, *, bn: int = TILE_COLUMNS) -> tuple[int, int, int]:
    return (triton.cdiv(columns, bn), 1, 1)


@triton.jit
def _decode_gemv(
    X,
    W,
    Out,
    Bias,
    ROWS: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    TILE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    """Stream one row tile of the weight and reduce over the inner dimension.

    ``TILE`` rows are accumulated with one BF16 tensor-core dot per inner tile.
    Source rows at or past ``ROWS`` are masked, so padding them to the tensor
    -core tile costs no traffic; output columns at or past ``N`` are masked.
    ``K`` is a multiple of ``BK`` (enforced by ``decode_gemv_supported`` and
    ``DECODE_GEMV_CONTRACT``).
    """
    tile = tl.program_id(0).to(tl.int64)
    n = tile * BN + tl.arange(0, BN).to(tl.int64)
    rows = tl.arange(0, TILE).to(tl.int64)
    column_mask = n < N
    row_mask = rows < ROWS
    acc = tl.zeros((TILE, BN), tl.float32)
    for base in range(0, K, BK):
        k = base + tl.arange(0, BK).to(tl.int64)
        x = tl.load(X + rows[:, None] * K + k[None, :], row_mask[:, None], 0.0)
        w = tl.load(W + n[None, :] * K + k[:, None], column_mask[None, :], 0.0)
        acc = tl.dot(x, w, acc)
    if HAS_BIAS:
        acc += tl.load(Bias + n, mask=column_mask, other=0.0)[None, :].to(tl.float32)
    tl.store(
        Out + rows[:, None] * N + n[None, :],
        acc.to(tl.bfloat16),
        row_mask[:, None] & column_mask[None, :],
    )


@triton.jit
def _decode_gemv_vec(
    X,
    W,
    Out,
    Bias,
    K: tl.constexpr,
    N: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    """Stream contiguous ``[BN, BK]`` weight rows with evict-first loads for single-row GEMV.

    Accumulates the dot product and adds bias in FP32 before BF16 output rounding.
    ``K`` is a multiple of ``BK`` (enforced by ``DECODE_GEMV_CONTRACT``).
    """
    tile = tl.program_id(0).to(tl.int64)
    n = tile * BN + tl.arange(0, BN).to(tl.int64)
    column_mask = n < N
    acc = tl.zeros((BN,), dtype=tl.float32)
    for base in range(0, K, BK):
        k = base + tl.arange(0, BK).to(tl.int64)
        x = tl.load(X + k).to(tl.float32)
        w = tl.load(
            W + n[:, None] * K + k[None, :],
            mask=column_mask[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        acc += tl.sum(w * x[None, :], axis=1)
    if HAS_BIAS:
        acc += tl.load(
            Bias + n,
            mask=column_mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
    tl.store(Out + n, acc.to(tl.bfloat16), mask=column_mask)


def decode_gemv_kernel_and_schedule(query: DecodeGemvQuery, tactic: tuple):
    """Return ``(kernel, grid, options)`` for a Triton tactic, or ``(None, None, None)`` for torch."""
    backend = str(tactic[0])
    if backend == "torch":
        return None, None, None
    if backend == "triton":
        _, bn, bk, num_warps, num_stages = tactic
        return (
            _decode_gemv,
            decode_gemv_grid(query.out_features, bn=bn),
            decode_gemv_options(
                query.rows,
                query.in_features,
                query.out_features,
                bias=True,
                bn=bn,
                bk=bk,
                num_warps=num_warps,
                num_stages=num_stages,
            ),
        )
    if backend == "triton_vec":
        _, bn, bk, num_warps = tactic
        return (
            _decode_gemv_vec,
            decode_gemv_grid(query.out_features, bn=bn),
            decode_gemv_vec_options(
                query.in_features,
                query.out_features,
                bn=bn,
                bk=bk,
                num_warps=num_warps,
            ),
        )
    raise ValueError(f"unsupported flare.decode_gemv backend {backend!r}")


def _default_autotune_effort() -> str:
    capture = load_b12x_symbol("b12x.preparation", "capture_autotune_effort")
    if capture is None:
        capture = load_b12x_symbol("b12x.preparation._efficiency", "capture_autotune_effort")
    if capture is None:
        return AutotuneEffort.DEFAULT.value
    effort = capture()
    return getattr(effort, "value", str(effort))


def _device_identity(device) -> DeviceIdentity | None:
    if device is None:
        return None
    return getattr(device, "identity", device)


@dataclass(frozen=True)
class DecodeGemvQuery:
    rows: int
    in_features: int
    out_features: int
    has_bias: bool
    autotune_effort: str = field(default_factory=_default_autotune_effort)

    def __post_init__(self) -> None:
        if isinstance(self.autotune_effort, AutotuneEffort):
            object.__setattr__(self, "autotune_effort", self.autotune_effort.value)


def _legal_tactics(query: DecodeGemvQuery, device: DeviceIdentity | None = None) -> tuple:
    del device
    return tuple(
        tactic
        for tactic in DECODE_GEMV_TACTICS
        if tactic[0] == "torch" or query.in_features % tactic[2] == 0
    )


def _validate_decode_gemv_query(query, device) -> None:
    del device
    if not isinstance(query, DecodeGemvQuery):
        raise TypeError("flare.decode_gemv queries must be DecodeGemvQuery")
    for name in ("rows", "in_features", "out_features"):
        value = getattr(query, name)
        if type(value) is not int or value <= 0:
            raise ValueError(f"flare.decode_gemv {name} must be a positive integer")
    if type(query.has_bias) is not bool or not query.has_bias:
        raise ValueError("flare.decode_gemv requires has_bias=True")
    if not 1 <= query.rows <= MAX_ROWS:
        raise ValueError(f"flare.decode_gemv rows must be in [1, {MAX_ROWS}], got {query.rows}")
    if not _wide_inner_supported(query.in_features, query.out_features):
        raise ValueError(
            f"flare.decode_gemv geometry ({query.in_features}, {query.out_features}) "
            f"outside supported bounds"
        )
    if type(query.autotune_effort) is not str or query.autotune_effort not in _VALID_AUTOTUNE_EFFORTS:
        raise ValueError(
            f"flare.decode_gemv autotune_effort must be one of "
            f"{tuple(sorted(_VALID_AUTOTUNE_EFFORTS))}, got {query.autotune_effort!r}"
        )


def _validate_decode_gemv_tactic(query: DecodeGemvQuery, tactic) -> None:
    if tactic not in _legal_tactics(query):
        raise ValueError(f"{tactic!r} is not a legal flare.decode_gemv tactic")


def _validate_decode_gemv_config(query, config, device) -> None:
    del device
    if not isinstance(config, NativeConfig):
        raise TypeError("flare.decode_gemv configs must be NativeConfig")
    _validate_decode_gemv_tactic(query, config.tactic)


_DECODE_GEMV_KNOBS = (Knob(name="tactic", values=None),)


def _decode_gemv_parameter_space(
    query: DecodeGemvQuery,
    device: DeviceIdentity | None = None,
) -> ParameterSpace:
    legal = _legal_tactics(query, device)
    identity = _device_identity(device)
    is_sm121 = identity is not None and identity.compute_capability == (12, 1)
    sm121_default = (
        _SM121_DEFAULT_TACTICS_BY_K.get(query.in_features)
        if is_sm121 and query.out_features <= _SM121_DEFAULT_MAX_OUT_FEATURES
        else None
    )

    def _is_default_efficient(assignment) -> bool:
        if sm121_default is None:
            return True
        return assignment["tactic"] in sm121_default

    return ParameterSpace.create(
        _DECODE_GEMV_KNOBS,
        values={"tactic": legal},
        efficiency_predicates=(_is_default_efficient,),
        autotune_effort=query.autotune_effort,
    )


def _compile_query_payload(query: DecodeGemvQuery) -> FrozenMapping:
    return FrozenMapping(
        {
            "rows": query.rows,
            "in_features": query.in_features,
            "out_features": query.out_features,
            "has_bias": query.has_bias,
        }
    )


_DECODE_GEMV_QUERY_FIELDS = frozenset(field.name for field in fields(DecodeGemvQuery))

DECODE_GEMV_CONTRACT = TuningContract(
    component_id="flare.decode_gemv",
    query_schema_version=2,
    config_schema_version=1,
    candidate_contract_version=2,
    query_fields=_DECODE_GEMV_QUERY_FIELDS,
    config_fields=frozenset({"tactic"}),
    encode_query=lambda query: {name: getattr(query, name) for name in _DECODE_GEMV_QUERY_FIELDS},
    encode_config=NativeConfig.to_dict,
    decode_config=NativeConfig.from_config,
    validate_query=_validate_decode_gemv_query,
    validate_config=_validate_decode_gemv_config,
    default_config=lambda query, device: NativeConfig(DEFAULT_TRITON_TACTIC),
    knobs=_DECODE_GEMV_KNOBS,
    parameters=_decode_gemv_parameter_space,
    semantic_version=1,
)


@program_cache(scope="preparation")
def compile_decode_gemv(payload, tactic, ordinal):
    raw = dict(payload)
    raw["autotune_effort"] = AutotuneEffort.DEFAULT.value
    query = DecodeGemvQuery(**raw)
    resolved = _tactic(tactic)
    _validate_decode_gemv_query(query, None)
    _validate_decode_gemv_tactic(query, resolved)
    kernel, grid, options = decode_gemv_kernel_and_schedule(query, resolved)
    if kernel is None:
        return {}
    # Meta tensors carry data_ptr == 0 (16-byte aligned); decode_gemv_supported
    # and UnquantizedProjection.run_into enforce POINTER_ALIGNMENT == 16 on all
    # runtime operands to match Triton's divisibility=16 specialization.
    source = torch.empty((query.rows, query.in_features), dtype=torch.bfloat16, device="meta")
    weight = torch.empty((query.out_features, query.in_features), dtype=torch.bfloat16, device="meta")
    output = torch.empty((query.rows, query.out_features), dtype=torch.bfloat16, device="meta")
    bias = torch.empty((query.out_features,), dtype=torch.bfloat16, device="meta")
    with torch.cuda.device(ordinal), compile_only_launches():
        program = b12x_launch_triton(
            kernel,
            grid,
            source,
            weight,
            output,
            bias,
            **options,
        )
        return {"gemv": program}


@dataclass(frozen=True)
class DecodeGemvState:
    query: DecodeGemvQuery
    tactic: tuple
    grid: tuple[int, int, int] | None
    options: dict | None
    program: object | None

    @property
    def backend(self) -> str:
        return str(self.tactic[0])

    def run(
        self,
        source: torch.Tensor,
        weight: torch.Tensor,
        output: torch.Tensor,
        bias: torch.Tensor,
    ) -> torch.Tensor:
        if self.backend == "torch":
            torch.addmm(bias, source, weight.T, beta=1.0, alpha=1.0, out=output)
            return output
        self.program[self.grid](source, weight, output, bias)
        return output


def decode_gemv_plan(query: DecodeGemvQuery, device) -> Plan:
    """Declare a preparation-managed decode GEMV plan for ``query`` on ``device``."""
    _validate_decode_gemv_query(query, None)
    device = torch.device(device)
    payload = _compile_query_payload(query)

    def compile_jobs(tactic, detected):
        resolved = _tactic(tactic)
        if resolved[0] == "torch":
            return ()
        return (
            CompileJob.create(
                "hyperflare_recipes.components.decode_gemv:compile_decode_gemv",
                payload,
                resolved,
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def materialize(tactic, ordinal: int):
        resolved = _tactic(tactic)
        kernel, grid, options = decode_gemv_kernel_and_schedule(query, resolved)
        if kernel is None:
            return DecodeGemvState(
                query=query,
                tactic=resolved,
                grid=None,
                options=None,
                program=None,
            )
        programs = compile_decode_gemv(payload, resolved, ordinal)
        load_programs(programs)
        return attach_programs(
            DecodeGemvState(
                query=query,
                tactic=resolved,
                grid=grid,
                options=options,
                program=programs["gemv"],
            ),
            programs["gemv"],
        )

    return custom_plan(
        contract=DECODE_GEMV_CONTRACT,
        query=query,
        compile_jobs=lambda config, detected: compile_jobs(config.tactic, detected),
        memory_requirements=lambda config, detected: MemoryRequirements(),
        materialize=lambda selection, detected: materialize(selection.config.tactic, detected.ordinal),
        device=device,
    )
