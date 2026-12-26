# SPDX-FileCopyrightText: Copyright (c) 2026 Antonio Fiumano (@repne, https://github.com/repne/isocast)
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared SM120/SM121 IsoCast v3 compressed paged KV decode component.

Adapts ``b12x.attention.isocast`` (ported from Antonio Fiumano / @repne's
``repne/isocast``, Apache-2.0) to Hyperflare recipes and ``aot_forward`` graph
capture. Maps the 6 contiguous 128 B-aligned plane-major super-block slabs
(512 tokens / 16 cells per page) directly onto Helios opaque ``PAGED_KEY_VALUE``
regions with zero runtime-contract or Helios changes.
"""

from __future__ import annotations

import math

import torch
from b12x.attention import isocast
from b12x.preparation import plan_from_handle

from ignition.preparation.scratch import planned_scratch
from ignition.preparation.tuning import declare, register_finalizer


def isocast_cache_plane_specs(
    num_pages: int,
    num_kv_heads: int,
    head_dim: int,
) -> tuple[tuple[str, tuple[int, ...], str], ...]:
    """Return the 6 opaque Helios page-major plane specs for ``PagedIsoCastPool``."""
    return isocast.plane_specs(num_pages, num_kv_heads, head_dim)


def pool_from_planes(
    planes: tuple[torch.Tensor, ...] | list[torch.Tensor],
) -> isocast.PagedIsoCastPool:
    """Wrap 6 contiguous Helios opaque plane slabs as a zero-copy ``PagedIsoCastPool``."""
    if len(planes) != 6:
        raise ValueError(f"IsoCast requires exactly 6 plane tensors, got {len(planes)}")
    plane_p1, cell_stats, plane_mo, plane_v, s_v, plane_k_lsb = planes
    return isocast.PagedIsoCastPool(
        plane_p1=plane_p1,
        cell_stats=cell_stats,
        plane_mo=plane_mo,
        plane_v=plane_v,
        s_V=s_v,
        plane_k_lsb=plane_k_lsb,
    )


@torch.library.custom_op(
    "flare::isocast_decode",
    mutates_args=("k_exact", "v_exact", "output", "output_lse", "scratch"),
)
def _isocast_decode(
    q: torch.Tensor,
    k_exact: torch.Tensor,
    v_exact: torch.Tensor,
    plane_p1: torch.Tensor,
    cell_stats: torch.Tensor,
    plane_mo: torch.Tensor,
    plane_v: torch.Tensor,
    s_v: torch.Tensor,
    plane_k_lsb: torch.Tensor,
    page_table: torch.Tensor,
    num_cells_per_req: torch.Tensor,
    t_ex_per_req: torch.Tensor,
    signs: torch.Tensor,
    output: torch.Tensor,
    output_lse: torch.Tensor | None,
    scratch: list[torch.Tensor],
    k_new: torch.Tensor | None,
    v_new: torch.Tensor | None,
    signs_q: torch.Tensor | None,
    signs_k: torch.Tensor | None,
    omega_rms: torch.Tensor | None,
    k_ex_slot_ids: torch.Tensor | None,
    max_cells: int,
    softmax_scale: float,
    handle: int,
) -> None:
    plan = plan_from_handle(handle)
    pool = pool_from_planes((plane_p1, cell_stats, plane_mo, plane_v, s_v, plane_k_lsb))
    binding = isocast.bind(
        plan,
        scratch=scratch,
        q=q,
        k_exact=k_exact,
        v_exact=v_exact,
        pool=pool,
        page_table=page_table,
        num_cells_per_req=num_cells_per_req,
        t_ex_per_req=t_ex_per_req,
        max_cells=max_cells,
        signs=signs,
        output=output,
        output_lse=output_lse,
        k_new=k_new,
        v_new=v_new,
        signs_q=signs_q,
        signs_k=signs_k,
        omega_rms=omega_rms,
        k_ex_slot_ids=k_ex_slot_ids,
        softmax_scale=softmax_scale,
    )
    isocast.run(binding)


@_isocast_decode.register_fake
def _fake_isocast_decode(
    q,
    k_exact,
    v_exact,
    plane_p1,
    cell_stats,
    plane_mo,
    plane_v,
    s_v,
    plane_k_lsb,
    page_table,
    num_cells_per_req,
    t_ex_per_req,
    signs,
    output,
    output_lse,
    scratch,
    k_new,
    v_new,
    signs_q,
    signs_k,
    omega_rms,
    k_ex_slot_ids,
    max_cells,
    softmax_scale,
    handle,
) -> None:
    pass


class PreparedIsoCastAttention:
    """Prepared IsoCast v3 compressed paged GQA decode operator for recipe graphs.

    Declares a ``b12x.attention.isocast`` plan during preparation so split-K,
    exact-tail decoupling, and Pass-2 tiling are fitted to the target GPU via
    ``ISOCAST_TUNING``. Supports both bound execution (pinned scratch arena)
    and ``functional(session=...)`` execution for ``aot_forward`` /
    ``torch.compile(fullgraph=True)`` capture with unbacked ``plan.handle``
    ``SymInt`` inputs.
    """

    def __init__(
        self,
        *,
        caps: isocast.Caps,
        session,
        name: str,
        workspace=None,
        override: isocast.IsoCastConfig | None = None,
        softmax_scale: float | None = None,
        bound_operands: dict[str, object] | None = None,
    ) -> None:
        self.caps = caps
        self.plan = isocast.plan(caps, override=override)
        resolved_scale = (
            float(softmax_scale)
            if softmax_scale is not None
            else 1.0 / math.sqrt(float(caps.head_dim))
        )
        if not math.isfinite(resolved_scale) or resolved_scale <= 0.0:
            raise ValueError(f"softmax_scale must be finite and positive, got {resolved_scale}")
        self.softmax_scale = resolved_scale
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
                raise ValueError("bound PreparedIsoCastAttention requires a workspace")
            scratch = planned_scratch(self.plan.scratch_specs(), self.workspace)
            self.binding = isocast.bind(
                self.plan,
                scratch=scratch,
                softmax_scale=self.softmax_scale,
                **self._bound_operands,
            )

        register_finalizer(session, finalize, workspace=workspace)

    def functional(self, *, session) -> PreparedIsoCastAttention:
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
        q: torch.Tensor | None = None,
        k_exact: torch.Tensor | None = None,
        v_exact: torch.Tensor | None = None,
        planes: tuple[torch.Tensor, ...] | list[torch.Tensor] | None = None,
        page_table: torch.Tensor | None = None,
        num_cells_per_req: torch.Tensor | None = None,
        t_ex_per_req: torch.Tensor | None = None,
        signs: torch.Tensor | None = None,
        *,
        max_cells: int | None = None,
        k_new: torch.Tensor | None = None,
        v_new: torch.Tensor | None = None,
        signs_q: torch.Tensor | None = None,
        signs_k: torch.Tensor | None = None,
        omega_rms: torch.Tensor | None = None,
        k_ex_slot_ids: torch.Tensor | None = None,
        softmax_scale: float | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if not self._functional:
            if self.binding is None:
                raise RuntimeError("PreparedIsoCastAttention must be finalized before bound call")
            if any(
                arg is not None
                for arg in (
                    q, k_exact, v_exact, planes, page_table, num_cells_per_req, t_ex_per_req, signs,
                    max_cells, k_new, v_new, signs_q, signs_k, omega_rms, k_ex_slot_ids, softmax_scale,
                )
            ):
                raise ValueError(
                    "PreparedIsoCastAttention bound calls do not accept replacement operands; call functional() first"
                )
            return isocast.run(self.binding)

        if q is None or k_exact is None or v_exact is None or page_table is None:
            raise ValueError("functional IsoCast call requires q, k_exact, v_exact, and page_table")
        if num_cells_per_req is None or t_ex_per_req is None or signs is None:
            raise ValueError("functional IsoCast call requires num_cells_per_req, t_ex_per_req, and signs")
        if planes is None or len(planes) != 6:
            raise ValueError(
                f"functional IsoCast call requires 6 plane tensors, got {0 if planes is None else len(planes)}"
            )
        if self.scratch_layout is None:
            raise RuntimeError("functional PreparedIsoCastAttention was not finalized")

        query = self.plan.query
        batch = int(q.shape[0])
        if batch > int(self.caps.max_batch):
            raise ValueError(
                f"IsoCast batch ({batch}) exceeds prepared max_batch ({self.caps.max_batch})"
            )
        output = torch.empty(
            (batch, 1, query.num_q_heads, query.head_dim),
            dtype=torch.bfloat16,
            device=q.device,
        )
        output_lse = (
            torch.empty((batch, query.num_q_heads), dtype=torch.float32, device=q.device)
            if query.return_lse
            else None
        )
        scratch = [
            torch.empty(shape, dtype=dtype, device=q.device)
            for shape, dtype in self.scratch_layout
        ]
        resolved_cells = (
            int(max_cells)
            if max_cells is not None
            else int(page_table.shape[1]) * isocast.PAGE_CELLS
        )
        max_prepared_cells = int(self.caps.max_pages_per_req) * isocast.PAGE_CELLS
        if resolved_cells < 0 or resolved_cells > max_prepared_cells:
            raise ValueError(
                f"IsoCast max_cells ({resolved_cells}) exceeds prepared capacity ({max_prepared_cells})"
            )
        scale = self.softmax_scale if softmax_scale is None else float(softmax_scale)
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError(f"softmax_scale must be finite and positive, got {scale}")
        plane_p1, cell_stats, plane_mo, plane_v, s_v, plane_k_lsb = planes
        _isocast_decode(
            q,
            k_exact,
            v_exact,
            plane_p1,
            cell_stats,
            plane_mo,
            plane_v,
            s_v,
            plane_k_lsb,
            page_table,
            num_cells_per_req,
            t_ex_per_req,
            signs,
            output,
            output_lse,
            scratch,
            k_new,
            v_new,
            signs_q,
            signs_k,
            omega_rms,
            k_ex_slot_ids,
            resolved_cells,
            scale,
            self.plan.handle,
        )
        return output if output_lse is None else (output, output_lse)


__all__ = [
    "PreparedIsoCastAttention",
    "isocast_cache_plane_specs",
    "pool_from_planes",
]
