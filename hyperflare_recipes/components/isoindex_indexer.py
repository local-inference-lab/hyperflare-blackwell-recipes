# SPDX-FileCopyrightText: Copyright (c) 2026 Antonio Fiumano (@repne, https://github.com/repne/isoindex)
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared SM120/SM121 IsoIndex two-pass 2-bit sparse attention indexer component.

Adapts ``b12x.attention.isoindex`` (ported from Antonio Fiumano / @repne's
``repne/isoindex``, Apache-2.0) to Hyperflare recipes and ``aot_forward`` graph
capture for both QSA (``H=4, K=512``) and signed-weight DSA64 (``H=64, K=2048``).
Maps the 3 contiguous page-major slabs (``PAGE_SIZE_GROUPS=32``, 128 tokens/page
for ``G=4``, 32 tokens/page for ``G=1``) directly onto Helios opaque
``PAGED_LATENT`` cache regions with zero Helios changes.
"""

from __future__ import annotations

import torch
from b12x.attention import isoindex
from b12x.preparation import plan_from_handle

from ignition.preparation.scratch import planned_scratch
from ignition.preparation.tuning import declare, register_finalizer


def isoindex_cache_plane_specs(
    num_pages: int,
    lsb_bits: int = 4,
) -> tuple[tuple[str, tuple[int, ...], str], ...]:
    """Return the 3 opaque Helios page-major plane specs for ``IsoIndexPagedPool``."""
    return isoindex.plane_specs(num_pages, lsb_bits)


def pool_from_planes(
    planes: tuple[torch.Tensor, ...] | list[torch.Tensor],
) -> isoindex.IsoIndexPagedPool:
    """Wrap 3 contiguous Helios opaque plane slabs as a zero-copy ``IsoIndexPagedPool``."""
    if len(planes) != 3:
        raise ValueError(f"IsoIndex requires exactly 3 plane tensors, got {len(planes)}")
    msb_u8, lsb_u8, scale_s2 = planes
    return isoindex.IsoIndexPagedPool(msb_u8=msb_u8, lsb_u8=lsb_u8, scale_s2=scale_s2)


@torch.library.custom_op(
    "flare::isoindex_select",
    mutates_args=("selected_positions", "scratch"),
)
def _isoindex_select(
    index_query: torch.Tensor,
    msb_u8: torch.Tensor,
    lsb_u8: torch.Tensor,
    scale_s2: torch.Tensor,
    mu_k_nope: torch.Tensor,
    gq_rope: torch.Tensor,
    gk_rope: torch.Tensor,
    gq_nope: torch.Tensor,
    gk_nope: torch.Tensor,
    rad128: torch.Tensor,
    comp_block_table: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    selected_positions: torch.Tensor,
    head_weights: torch.Tensor | None,
    request_ids: torch.Tensor | None,
    q_norm_w: torch.Tensor | None,
    rope_cos: torch.Tensor | None,
    rope_sin: torch.Tensor | None,
    scratch: list[torch.Tensor],
    z_param: float,
    rms_eps: float,
    handle: int,
) -> None:
    plan = plan_from_handle(handle)
    pool = isoindex.IsoIndexPagedPool(msb_u8=msb_u8, lsb_u8=lsb_u8, scale_s2=scale_s2)
    gauge = isoindex.IsoIndexGauge(
        mu_k_nope=mu_k_nope,
        gq_rope=gq_rope,
        gk_rope=gk_rope,
        GQ_nope=gq_nope,
        GK_nope=gk_nope,
        rad128=rad128,
    )
    binding = isoindex.bind(
        plan,
        scratch=scratch,
        pool=pool,
        gauge=gauge,
        index_query=index_query,
        comp_block_table=comp_block_table,
        query_positions=query_positions,
        sequence_lengths=sequence_lengths,
        selected_positions=selected_positions,
        head_weights=head_weights,
        request_ids=request_ids,
        q_norm_w=q_norm_w,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        z_param=z_param,
        rms_eps=rms_eps,
    )
    isoindex.run(binding)


@_isoindex_select.register_fake
def _fake_isoindex_select(
    index_query,
    msb_u8,
    lsb_u8,
    scale_s2,
    mu_k_nope,
    gq_rope,
    gk_rope,
    gq_nope,
    gk_nope,
    rad128,
    comp_block_table,
    query_positions,
    sequence_lengths,
    selected_positions,
    head_weights,
    request_ids,
    q_norm_w,
    rope_cos,
    rope_sin,
    scratch,
    z_param,
    rms_eps,
    handle,
) -> None:
    pass


class PreparedIsoIndexSelector:
    """Prepared IsoIndex Stage-1 sparse attention selector for QSA and DSA64 recipes.

    Declares a ``b12x.attention.isoindex`` plan during preparation so wave
    multipliers and QSA kernel variants are tuned on the target GPU via
    ``ISOINDEX_TUNING``. Supports both bound execution (pinned scratch arena)
    and ``functional(session=...)`` execution for ``aot_forward`` /
    ``torch.compile(fullgraph=True)`` capture with unbacked ``plan.handle``
    ``SymInt`` inputs.
    """

    def __init__(
        self,
        *,
        caps: isoindex.Caps,
        session,
        name: str,
        workspace=None,
        override: isoindex.IsoIndexConfig | None = None,
        z_param: float = 1.0,
        rms_eps: float = 1e-6,
        bound_operands: dict[str, object] | None = None,
    ) -> None:
        self.caps = caps
        self.plan = isoindex.plan(caps, override=override)
        self.z_param = float(z_param)
        self.rms_eps = float(rms_eps)
        self.workspace = workspace
        self._bound_operands = None if bound_operands is None else dict(bound_operands)
        self.binding = None
        self.scratch_layout: tuple[tuple[tuple[int, ...], torch.dtype], ...] | None = None
        self._functional = False

        benchmark = self.plan._benchmark_call
        declare(
            session,
            (
                self.plan.request(
                    name=name,
                    prepare_call=benchmark,
                    benchmark_call=benchmark,
                ),
            ),
        )

        def finalize() -> None:
            if self._functional or self._bound_operands is None:
                return
            if self.workspace is None:
                raise ValueError("bound PreparedIsoIndexSelector requires a workspace")
            scratch = planned_scratch(self.plan.scratch_specs(), self.workspace)
            self.binding = isoindex.bind(
                self.plan,
                scratch=scratch,
                z_param=self.z_param,
                rms_eps=self.rms_eps,
                **self._bound_operands,
            )

        register_finalizer(session, finalize, workspace=workspace)

    def functional(self, *, session) -> PreparedIsoIndexSelector:
        """Switch to functional tracing mode for ``aot_forward`` graph capture."""
        if not self._functional:
            self._functional = True
            self._bound_operands = None
            self.binding = None
            self.workspace = None
            register_finalizer(session, self._finalize_functional)
        return self

    def _finalize_functional(self) -> None:
        self.scratch_layout = tuple(
            (tuple(spec.shape), spec.dtype) for spec in self.plan.scratch_specs()
        )
        self.workspace = None

    def __call__(
        self,
        index_query: torch.Tensor | None = None,
        planes: tuple[torch.Tensor, ...] | list[torch.Tensor] | None = None,
        gauge: isoindex.IsoIndexGauge | None = None,
        comp_block_table: torch.Tensor | None = None,
        query_positions: torch.Tensor | None = None,
        sequence_lengths: torch.Tensor | None = None,
        *,
        head_weights: torch.Tensor | None = None,
        request_ids: torch.Tensor | None = None,
        q_norm_w: torch.Tensor | None = None,
        rope_cos: torch.Tensor | None = None,
        rope_sin: torch.Tensor | None = None,
        z_param: float | None = None,
        rms_eps: float | None = None,
    ) -> torch.Tensor:
        if not self._functional:
            if self.binding is None:
                raise RuntimeError("PreparedIsoIndexSelector must be finalized before bound call")
            if any(
                arg is not None
                for arg in (
                    index_query, planes, gauge, comp_block_table, query_positions, sequence_lengths,
                    head_weights, request_ids, q_norm_w, rope_cos, rope_sin, z_param, rms_eps,
                )
            ):
                raise ValueError(
                    "PreparedIsoIndexSelector bound calls do not accept replacement operands; call functional() first"
                )
            return isoindex.run(self.binding)

        if (
            index_query is None
            or comp_block_table is None
            or query_positions is None
            or sequence_lengths is None
        ):
            raise ValueError(
                "functional IsoIndex call requires index_query, comp_block_table, "
                "query_positions, and sequence_lengths"
            )
        if planes is None or len(planes) != 3:
            raise ValueError(
                f"functional IsoIndex call requires 3 plane tensors, got {0 if planes is None else len(planes)}"
            )
        if gauge is None:
            raise ValueError("functional IsoIndex call requires gauge")
        if self.scratch_layout is None:
            raise RuntimeError("functional PreparedIsoIndexSelector was not finalized")

        query = self.plan.query
        batch = int(index_query.shape[0])
        selected_positions = torch.empty(
            (batch, query.selection_width),
            dtype=torch.int32,
            device=index_query.device,
        )
        scratch = [
            torch.empty(shape, dtype=dtype, device=index_query.device)
            for shape, dtype in self.scratch_layout
        ]
        msb_u8, lsb_u8, scale_s2 = planes
        _isoindex_select(
            index_query,
            msb_u8,
            lsb_u8,
            scale_s2,
            gauge.mu_k_nope,
            gauge.gq_rope,
            gauge.gk_rope,
            gauge.GQ_nope,
            gauge.GK_nope,
            gauge.rad128,
            comp_block_table,
            query_positions,
            sequence_lengths,
            selected_positions,
            head_weights,
            request_ids,
            q_norm_w,
            rope_cos,
            rope_sin,
            scratch,
            self.z_param if z_param is None else float(z_param),
            self.rms_eps if rms_eps is None else float(rms_eps),
            self.plan.handle,
        )
        return selected_positions


__all__ = [
    "PreparedIsoIndexSelector",
    "isoindex_cache_plane_specs",
    "pool_from_planes",
]
