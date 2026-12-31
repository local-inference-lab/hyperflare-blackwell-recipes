# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Bind DeepInfer's router and normalization outputs to prepared expert storage.

This preparation module implements the MLP call used by DeepInfer decoder layers.
Routing arithmetic is DeepGEMM's reference implementation; Flare owns weight
placement and the serialized expert workspace. It is not a serving recipe.
"""

import math

import torch
from torch import nn

from ignition.preparation.persistent import persistent_copy
from ignition.preparation.rebuild_manifest import declare_module_buffers
from ignition.preparation.tensor_metadata import record_numeric_tensor


@torch.library.custom_op("flare::deepseek_reference_gate", mutates_args=("ids", "probabilities"))
def _gate(source: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor,
          image_bias: torch.Tensor | None, valid: torch.Tensor,
          image_mask: torch.Tensor | None, placement: torch.Tensor, counts: torch.Tensor,
          ids: torch.Tensor, probabilities: torch.Tensor, scaling: float) -> None:
    import deep_gemm

    deep_gemm.bf16_mega_gate(source, weight, num_topk=ids.shape[1],
        use_shared_as_routed=False, num_shared_experts=0, routed_scaling_factor=scaling,
        ep_rank=0, scoring_func="sqrtsoftplus", mask=valid, bias=bias,
        image_bias=image_bias if image_mask is not None else None,
        image_token_mask=image_mask, to_physical_map=placement, logical_count=counts,
        out=(ids, probabilities))


@_gate.register_fake
def _gate_fake(source, weight, bias, image_bias, valid, image_mask, placement, counts,
               ids, probabilities, scaling):
    pass


class ReferenceExperts(nn.Module):
    """Reference MoE composition with a prepared operation for each row capacity.

    ``placement`` maps each canonical expert to one physical row, with host rows
    preceding HBM rows. Its owner may publish updates only between drained graph
    executions. All operations share weights and workspace. Image tokens use
    the checkpoint's image routing bias; masked tokens have no routed demand.
    """

    @classmethod
    def prepare(cls, weights, rows, *, weight, bias, image_bias, scaling,
                scoring_func, clamp, session, name, compute_sm_count=0,
                tiled_weights=False):
        """Declare row variants over one layer's residency-owned weight planes."""
        from hyperflare_recipes.components.megamoe import PreparedMegaMoe

        rows = tuple(rows)
        g = weights.workspace.geometry
        if (not rows or len(set(rows)) != len(rows)
                or any(type(row) is not int or not 0 < row <= g.capacity for row in rows)):
            raise ValueError("reference expert row variants must fit their shared workspace")
        device = weights.workspace.buffer.device
        example = torch.zeros(max(rows), g.hidden, dtype=torch.bfloat16, device=device)
        ids = torch.arange(g.top_k, dtype=torch.int32, device=device).expand(max(rows), -1).contiguous()
        probabilities = torch.full((max(rows), g.top_k), 1 / g.top_k, device=device)
        padding = torch.zeros(max(rows), dtype=torch.bool, device=device)
        csf_handle = getattr(weights, "csf_handle", None)
        csf_scales = getattr(weights, "csf_scales", None)
        csf_desc = None if csf_handle is None else csf_handle.desc
        csf_control = None if csf_handle is None else csf_handle.control
        operations = {row: PreparedMegaMoe(example[:row], ids[:row], probabilities[:row], padding[:row],
            weights.routed, weights.shared, workspace=weights.workspace, host_tier=weights.host_tier,
            host_shared_first=True, clamp=clamp, session=session, name=f"{name}.{row}",
            compute_sm_count=compute_sm_count,
            csf_scales=csf_scales, csf_desc=csf_desc, csf_control=csf_control,
            tiled_weights=tiled_weights) for row in rows}
        return cls(operations, weight=weight, bias=bias, image_bias=image_bias,
                   placement=weights.expert_map.reshape(-1, 1), scaling=scaling, scoring_func=scoring_func)

    def __init__(self, operations, *, weight, bias, image_bias, placement, scaling,
                 scoring_func):
        super().__init__()
        self.operations = dict(operations)
        if not self.operations:
            raise ValueError("reference experts require prepared row capacities")
        first = next(iter(self.operations.values()))
        g = first.workspace.geometry
        device = first.workspace.buffer.device
        canonical_experts = weight.shape[0]
        if not 0 < canonical_experts <= g.experts:
            raise ValueError("reference router must fit the physical expert rows")
        if scoring_func != "sqrtsoftplus" or not math.isfinite(scaling):
            raise ValueError("reference routing requires sqrtsoftplus and finite scaling")
        for rows, op in self.operations.items():
            if (rows != op.plan.query.rows or op.workspace is not first.workspace
                    or len(op.matrices) != len(first.matrices)
                    or any(a is not b for a, b in zip(op.matrices, first.matrices))
                    or op.host_tier is not first.host_tier):
                raise ValueError("reference expert capacities must share weights, tiers and workspace")
            if op.host_tier is not None and g.shared_experts and not op.plan.query.host_shared_first:
                raise ValueError("reference experts require shared-first host accumulation")
        for name, tensor, shape, dtype in (
            ("weight", weight, (canonical_experts, g.hidden), torch.bfloat16),
            ("bias", bias, (canonical_experts,), torch.float32),
            ("placement", placement, (canonical_experts, 1), torch.int32),
        ):
            if (tensor.shape != shape or tensor.dtype != dtype
                    or tensor.device != device or not tensor.is_contiguous()):
                raise ValueError(f"reference router {name} has incompatible geometry, dtype or device")
            self.register_buffer(name, tensor)
        if image_bias is not None and (
                image_bias.shape != bias.shape or image_bias.dtype != bias.dtype
                or image_bias.device != device or not image_bias.is_contiguous()):
            raise ValueError("reference image routing bias must match text routing bias geometry")
        physical = placement.detach().cpu().flatten()
        if (physical.unique().numel() != canonical_experts
                or int(physical.min()) < 0 or int(physical.max()) >= g.experts):
            raise ValueError("reference expert placement must select distinct valid physical rows")
        self.register_buffer("image_bias", image_bias)
        self.register_buffer("counts", persistent_copy(torch.ones(canonical_experts, dtype=torch.int32, device=device)))
        for tensor in (weight, bias, image_bias, placement, self.counts):
            if tensor is not None:
                record_numeric_tensor(tensor)
        self.scaling = float(scaling)
        self._sm103_router_handles = {}
        self._sm103_router_part_buf = None
        self._sm103_aux_stream = 0
        self._sm103_shadow_lookahead = None

    def bind_sm103_aux_stream(self, aux_stream_handle: int) -> None:
        """Bind an auxiliary CUDA stream handle to offload predictor scoring behind MegaMoE."""
        self._sm103_aux_stream = int(aux_stream_handle)

    def bind_sm103_shadow_lookahead(
        self,
        *,
        config,
        weight: torch.Tensor,
        logit_bias: torch.Tensor | None,
        correction_bias: torch.Tensor | None,
        target_live_slot_map: torch.Tensor,
        queue_header: torch.Tensor,
        out_logits: torch.Tensor,
        workspace_buffer: torch.Tensor,
        kernel_cache,
        max_rows: int,
    ) -> None:
        """Bind a picklable cross-layer shadow lookahead publisher targeting a downstream dynamic layer."""
        if type(max_rows) is not int or max_rows < 1 or max_rows > int(out_logits.shape[0]):
            raise ValueError("shadow lookahead max_rows must be in [1, out_logits.shape[0]]")
        if weight.ndim != 2 or weight.dtype != torch.bfloat16 or not weight.is_contiguous():
            raise ValueError("shadow lookahead weight must be a contiguous 2D BF16 tensor [E, H]")
        if int(weight.shape[0]) > int(out_logits.shape[1]):
            raise ValueError("shadow lookahead out_logits columns must cover weight expert count")
        self._sm103_shadow_lookahead = (
            config,
            weight,
            logit_bias,
            correction_bias,
            target_live_slot_map,
            queue_header,
            out_logits,
            workspace_buffer,
            str(kernel_cache),
            max_rows,
        )

    def bind_sm103_router(self, rows, *, workspace, kernel_cache, session, name):
        """Bind the high-occupancy SM103 BF16 router for supported decode row counts."""
        from hyperflare_recipes.components.sm103_router import (
            declare_sm103_router_plans, supports_sm103_router,
        )

        first = next(iter(self.operations.values()))
        g = first.workspace.geometry
        experts = int(self.weight.shape[0])
        if (self.placement.shape not in ((experts, 1), (experts,))
                or not supports_sm103_router(experts, int(g.hidden), int(g.top_k))):
            return ()
        eligible = tuple(sorted(r for r in rows if r in self.operations))
        if not eligible:
            return ()
        plans, handles = declare_sm103_router_plans(
            eligible, experts=experts, hidden=int(g.hidden), top_k=int(g.top_k),
            workspace=workspace, kernel_cache=kernel_cache, device=self.weight.device,
            session=session, name=name,
        )
        self._sm103_router_handles = handles
        self._sm103_router_part_buf = workspace.part_buf
        return plans

    def _run_gate(self, hidden_states_bf16, valid, image_mask, ids, probabilities, *, routes=None):
        handle = self._sm103_router_handles.get(hidden_states_bf16.shape[0])
        if handle is not None and self._sm103_router_part_buf is not None:
            from hyperflare_recipes.components.sm103_router import run_sm103_router

            run_sm103_router(
                hidden_states_bf16, self.weight, self.bias, self.image_bias,
                valid, image_mask, self.placement, self._sm103_router_part_buf,
                ids, probabilities, self.scaling, handle, routes=routes,
            )
            return
        _gate(hidden_states_bf16, self.weight, self.bias, self.image_bias,
              valid, image_mask, self.placement, self.counts,
              ids, probabilities, self.scaling)

    def _operation(self, rows):
        if rows not in self.operations:
            raise ValueError(f"reference experts have no prepared operation for {rows} rows")
        return self.operations[rows]

    def fused_norm_cast_kwargs(self, num_tokens):
        x, sf, _, _, shared_sf, block_m = self._operation(num_tokens).encoded_inputs()
        kwargs = dict(out=(x, sf), fp8_cast_params=dict(fmt="e4m3", num_per_channels=32,
            round_sf=True, use_packed_ue8m0=True, use_tma_aligned_col_major_sf=False),
            extra_sf_layout="mega_moe")
        if shared_sf is not None:
            kwargs.update(extra_sf_out=shared_sf, extra_sf_block_m=block_m)
        return kwargs

    def forward(self, hidden_states, hidden_states_bf16, input_metadata, *, expert_stage=None):
        op = self._operation(hidden_states_bf16.shape[0])
        _, _, ids, probabilities, _, _ = op.encoded_inputs()
        image_mask = getattr(input_metadata, "images_seq_mask", None)
        if image_mask is not None and self.image_bias is None:
            raise ValueError("image routing requires the checkpoint image bias")
        shadow = self._sm103_shadow_lookahead
        run_shadow = (
            shadow is not None
            and expert_stage is None
            and hidden_states_bf16.shape[0] <= shadow[9]
        )
        decouple = (
            expert_stage is None
            and op.host_tier is not None
            and op.plan.query.indirection
            and self._sm103_aux_stream != 0
            and self._sm103_router_handles.get(hidden_states_bf16.shape[0]) is not None
        )
        if decouple:
            from hyperflare_recipes.components.megamoe import (
                _layer_enter_snapshot_op,
                _predict_only_op,
            )

            _layer_enter_snapshot_op(
                hidden_states_bf16, op.control, op.live_slot_map, op.layer_epoch, op.plan.handle,
            )
            self._run_gate(hidden_states_bf16, input_metadata.valid_token_mask,
                           image_mask, ids, probabilities)
            pb = getattr(op.host_tier, "predictor_binding", None)
            if pb is not None:
                _predict_only_op(ids, op.live_slot_map, pb.queue_header, op.plan.handle, self._sm103_aux_stream)
            if run_shadow:
                from hyperflare_recipes.components.sm103_shadow_lookahead import (
                    join_sm103_shadow_lookahead,
                    run_sm103_shadow_lookahead,
                )

                s_cfg, s_w, s_lb, s_cb, s_map, s_qhdr, s_out, s_ws, s_kcache, _ = shadow
                run_sm103_shadow_lookahead(
                    hidden_states_bf16,
                    weight=s_w,
                    logit_bias=s_lb,
                    correction_bias=s_cb,
                    target_live_slot_map=s_map,
                    queue_header=s_qhdr,
                    valid_mask=input_metadata.valid_token_mask,
                    out_logits=s_out,
                    workspace_buffer=s_ws,
                    config=s_cfg,
                    aux_stream=self._sm103_aux_stream,
                    kernel_cache=s_kcache,
                )
                out = op.encoded(hidden_states_bf16, hidden_states, staged=expert_stage, layer_entered=True)
                join_sm103_shadow_lookahead(
                    out, hidden_states_bf16, input_metadata.valid_token_mask, self._sm103_aux_stream
                )
                return out
            return op.encoded(hidden_states_bf16, hidden_states, staged=expert_stage, layer_entered=True)
        self._run_gate(hidden_states_bf16, input_metadata.valid_token_mask,
                       image_mask, ids, probabilities)
        if run_shadow:
            from hyperflare_recipes.components.sm103_shadow_lookahead import (
                join_sm103_shadow_lookahead,
                run_sm103_shadow_lookahead,
            )

            s_cfg, s_w, s_lb, s_cb, s_map, s_qhdr, s_out, s_ws, s_kcache, _ = shadow
            run_sm103_shadow_lookahead(
                hidden_states_bf16,
                weight=s_w,
                logit_bias=s_lb,
                correction_bias=s_cb,
                target_live_slot_map=s_map,
                queue_header=s_qhdr,
                valid_mask=input_metadata.valid_token_mask,
                out_logits=s_out,
                workspace_buffer=s_ws,
                config=s_cfg,
                aux_stream=self._sm103_aux_stream,
                kernel_cache=s_kcache,
            )
            out = op.encoded(hidden_states_bf16, hidden_states, staged=expert_stage)
            join_sm103_shadow_lookahead(
                out, hidden_states_bf16, input_metadata.valid_token_mask, self._sm103_aux_stream
            )
            return out
        return op.encoded(hidden_states_bf16, hidden_states, staged=expert_stage)


declare_module_buffers(f"{ReferenceExperts.__module__}.{ReferenceExperts.__qualname__}",
                       ("weight", "bias", "image_bias"))
