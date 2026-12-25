# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared SwiGLU MLPs using b12x projections and caller-owned buffers."""

from dataclasses import dataclass

import torch
from b12x.norm import hyperconnection
from b12x.preparation import PreparedCall

from hyperflare_recipes.components.dense_epilogues import (
    PreparedFusedActDown,
    PreparedFusedSwiGLUDown,
    supports_fused_act_mxfp8_down,
    supports_fused_act_nvfp4_down,
    supports_fused_swiglu_down,
)
from hyperflare_recipes.components.linear import QuantizedProjection, UnquantizedProjection
from hyperflare_recipes.components.weights import MLPWeights
from ignition.preparation.tuning import declare


@dataclass(frozen=True)
class MLPScratch:
    gate_up: torch.Tensor
    intermediate: torch.Tensor
    output: torch.Tensor

    @classmethod
    def allocate(cls, tokens, hidden, intermediate, device, *, buffers=None):
        if any(type(value) is not int or value <= 0 for value in (tokens, hidden, intermediate)):
            raise ValueError("MLP scratch dimensions must be positive integers")
        return cls(*((torch.zeros((tokens, width), dtype=torch.bfloat16, device=device)
                      if buffers is None else buffers.zeros((tokens, width), torch.bfloat16))
                     for width in (2 * intermediate, intermediate, hidden)))

    def rows(self, tokens):
        if type(tokens) is not int or not 0 < tokens <= self.output.shape[0]:
            raise ValueError("MLP rows exceed scratch capacity")
        return MLPScratch(self.gate_up[:tokens], self.intermediate[:tokens], self.output[:tokens])


class PreparedMLP:
    """Dense or shared-expert MLP, including rank-local intermediate partitions.

    Gate/up projection rows are gate first, then up. The output is a partial
    hidden vector for sharded weights; the caller owns its collective reduction.
    All output and intermediate buffers must remain live through graph replay.
    """

    fused_swiglu_down = None
    fused_act_down = None

    def __init__(self, source, weights: MLPWeights, gate_up, intermediate, output, *,
                 session, name, workspace, swiglu_limit=float("inf"), round_silu=True,
                 activation_mode="auto", gate_up_bias=None, down_bias=None, clamp_after_silu=False,
                 swiglu_alpha=1., swiglu_beta=0., encoded=None, strided_a: bool = False):
        self.gate_up, self.intermediate, self.output = gate_up, intermediate, output
        self.swiglu_limit, self.round_silu = swiglu_limit, round_silu
        if source.ndim != 2 or intermediate.ndim != 2:
            raise ValueError("MLP input and intermediate must be matrices")
        tokens, hidden = source.shape
        width = intermediate.shape[1]
        for tensor, shape in ((source, (tokens, hidden)), (gate_up, (tokens, 2 * width)),
                              (intermediate, (tokens, width)), (output, (tokens, hidden))):
            if (tensor.dtype != torch.bfloat16 or tensor.shape != shape
                    or tensor.device != source.device or not tensor.is_contiguous()):
                raise ValueError("MLP buffers require contiguous BF16 storage with matching geometry and device")

        def projection(input, weight, out, suffix, bias, *, preencoded=None, allow_strided_a=False):
            from hyperflare_recipes.components.block_fp8 import BlockFP8Projection, BlockFP8Weight

            if isinstance(weight, BlockFP8Weight):
                if bias is not None or preencoded is not None:
                    raise ValueError("block-FP8 MLP projections do not support bias or preencoded MXFP8 inputs")
                return BlockFP8Projection(input, weight, out, session=session, name=f"{name}.{suffix}")
            if isinstance(weight, torch.Tensor):
                if preencoded is not None:
                    raise ValueError("unquantized MLP projections do not support preencoded MXFP8 inputs")
                return UnquantizedProjection(input, weight, out, session=session, name=f"{name}.{suffix}", bias=bias)
            return QuantizedProjection(input, weight, out, session=session,
                                       name=f"{name}.{suffix}", workspace=workspace,
                                       activation_mode=activation_mode, bias=bias, encoded=preencoded,
                                       **({"strided_a": True} if allow_strided_a else {}))

        self.up_projection = projection(
            source, weights.gate_up, gate_up, "gate_up", gate_up_bias,
            preencoded=encoded, allow_strided_a=strided_a,
        )
        self.fused_swiglu_down = None
        self.fused_act_down = None
        if supports_fused_swiglu_down(
            intermediate, weights.down, output,
            activation_mode=activation_mode, down_bias=down_bias, session=session,
        ):
            self.fused_swiglu_down = PreparedFusedSwiGLUDown(
                gate_up, weights.down, output, session=session, name=f"{name}.down",
                workspace=workspace,
                limit=swiglu_limit, round_silu=round_silu,
                clamp_after_silu=clamp_after_silu,
                swiglu_alpha=swiglu_alpha, swiglu_beta=swiglu_beta,
            )
            self.down_projection = self.fused_swiglu_down
            self.activation_plan = None
        else:
            if swiglu_limit == float("inf") and swiglu_alpha == 1.0 and swiglu_beta == 0.0:
                nvfp4_act = "silu_and_mul"
                nvfp4_oai_kwargs = {}
            elif swiglu_limit != float("inf") and swiglu_limit > 0.0 and not clamp_after_silu:
                nvfp4_act = "swigluoai"
                nvfp4_oai_kwargs = {
                    "swiglu_limit": swiglu_limit,
                    "swiglu_alpha": swiglu_alpha,
                    "swiglu_beta": swiglu_beta,
                }
            else:
                nvfp4_act = None
                nvfp4_oai_kwargs = {}
            if nvfp4_act is not None and supports_fused_act_nvfp4_down(
                intermediate, weights.down, output,
                activation=nvfp4_act, activation_mode=activation_mode,
                down_bias=down_bias, session=session,
                round_silu=round_silu, clamp_after_silu=clamp_after_silu,
            ):
                self.fused_act_down = PreparedFusedActDown(
                    gate_up, weights.down, output,
                    activation=nvfp4_act, session=session, name=f"{name}.down",
                    workspace=workspace, **nvfp4_oai_kwargs,
                )
                self.down_projection = self.fused_act_down
                self.activation_plan = None
            else:
                self.down_projection = projection(intermediate, weights.down, output, "down", down_bias)
                self.activation_plan = hyperconnection.plan(
                    hyperconnection.Caps(device=source.device, max_tokens=tokens, hidden_size=width),
                    invocation={"operation": "swiglu", "limit": swiglu_limit, "round_silu": round_silu,
                                "clamp_after_silu": clamp_after_silu,
                                "swiglu_alpha": swiglu_alpha, "swiglu_beta": swiglu_beta},
                )
                declare(session, (self.activation_plan.request(
                    name=f"{name}.swiglu", prepare_call=lambda state: PreparedCall(
                        run=lambda: state.launch(gate_up, gate_up, intermediate),
                    ),
                ),))
        self._functional_layout = None
        self._unquantized_addmm_residual = (
            self.fused_swiglu_down is None
            and self.fused_act_down is None
            and isinstance(self.down_projection, UnquantizedProjection)
            and not self.down_projection.fused
            and not self.down_projection.dense
            and self.down_projection.bias is None
            and self.down_projection.alpha == 1.0
            and tokens > 64
        )

    @property
    def supports_residual(self) -> bool:
        return (
            self.fused_swiglu_down is not None and self.fused_swiglu_down.supports_residual
        ) or self._unquantized_addmm_residual

    def functional(self, *, session):
        """Run the prepared MLP with compiler-local projection and activation outputs."""
        if self._functional_layout is None:
            self._functional_layout = (
                tuple(self.gate_up.shape), self.gate_up.stride(), self.gate_up.dtype,
                tuple(self.intermediate.shape), self.intermediate.stride(), self.intermediate.dtype,
                tuple(self.output.shape), self.output.stride(), self.output.dtype,
            )
            self.up_projection.functional(session=session)
            self.down_projection.functional(session=session)
            self.gate_up = self.intermediate = self.output = None
        return self

    def __call__(self, source, *, encoded_bases=None, residual=None):
        up_kwargs = {} if encoded_bases is None else {"encoded_bases": encoded_bases}
        fused_down = self.fused_swiglu_down or self.fused_act_down
        if fused_down is not None:
            if self._functional_layout is not None:
                gate_up = self.up_projection(source, **up_kwargs)
                return fused_down(gate_up, residual=residual)
            self.up_projection(source, **up_kwargs)
            return fused_down(self.gate_up, residual=residual)
        if self._functional_layout is not None:
            _, _, _, intermediate_shape, intermediate_stride, intermediate_dtype, _, _, _ = self._functional_layout
            gate_up = self.up_projection(source, **up_kwargs)
            intermediate = torch.empty_strided(intermediate_shape, intermediate_stride, dtype=intermediate_dtype,
                                               device=source.device)
            hyperconnection.run_swiglu(gate_up, limit=self.swiglu_limit,
                                      round_silu=self.round_silu, out=intermediate,
                                      plan=self.activation_plan)
            if residual is not None and self._unquantized_addmm_residual:
                return torch.addmm(residual, intermediate, self.down_projection.weight.T)
            result = self.down_projection(intermediate)
            return result if residual is None else result + residual
        self.up_projection(source, **up_kwargs)
        hyperconnection.run_swiglu(self.gate_up, limit=self.swiglu_limit,
                                  round_silu=self.round_silu, out=self.intermediate,
                                  plan=self.activation_plan)
        if residual is not None and self._unquantized_addmm_residual:
            torch.addmm(residual, self.intermediate, self.down_projection.weight.T, out=self.output)
            return self.output
        result = self.down_projection(self.intermediate)
        return result if residual is None else result + residual


class PreparedUngatedMLP:
    """Two projections with a BF16 ReLU-squared or SiLU intermediate."""

    fused_act_down = None

    def __init__(self, source, up_weight, down_weight, projected, intermediate, output, *,
                 activation, session, name, workspace, up_bias=None, down_bias=None,
                 activation_mode="auto", activation_scale=None,
                 up_activation_scale=None, down_activation_scale=None):
        if activation not in ("relu2", "silu"):
            raise ValueError("ungated MLP activation must be relu2 or silu")
        if (source.ndim != 2 or projected.ndim != 2 or projected.shape != intermediate.shape
                or projected.shape[0] != source.shape[0] or output.shape[0] != source.shape[0]
                or any(t.dtype != torch.bfloat16 or t.device != source.device or not t.is_contiguous()
                       for t in (source, projected, intermediate, output))):
            raise ValueError("ungated MLP buffers require matching contiguous BF16 rows")
        self.activation, self.intermediate = activation, intermediate

        def projection(x, weight, y, suffix, bias, scale):
            from hyperflare_recipes.components.tensor_fp8 import TensorFP8Projection, TensorFP8Weight

            if isinstance(weight, TensorFP8Weight):
                if bias is not None:
                    raise ValueError("tensor-FP8 MLP projections do not support bias")
                return TensorFP8Projection(x, weight, y, session=session, name=name + suffix)
            kwargs = dict(session=session, name=name + suffix, bias=bias)
            if isinstance(weight, torch.Tensor):
                return UnquantizedProjection(x, weight, y, **kwargs)
            return QuantizedProjection(x, weight, y, workspace=workspace, activation_mode=activation_mode,
                                       activation_scale=scale, **kwargs)

        up_scale = activation_scale if up_activation_scale is None else up_activation_scale
        down_scale = activation_scale if down_activation_scale is None else down_activation_scale
        self.up_projection = projection(source, up_weight, projected, ".up", up_bias, up_scale)
        self.fused_act_down = None
        if activation == "relu2" and (
            supports_fused_act_nvfp4_down(
                intermediate, down_weight, output,
                activation="relu2", activation_mode=activation_mode,
                down_bias=down_bias, activation_scale=down_scale, session=session,
            )
            or supports_fused_act_mxfp8_down(
                intermediate, down_weight, output,
                activation="relu2", activation_mode=activation_mode,
                down_bias=down_bias, activation_scale=down_scale, session=session,
            )
        ):
            self.fused_act_down = PreparedFusedActDown(
                projected, down_weight, output,
                activation="relu2", session=session, name=name + ".down",
                workspace=workspace, activation_scale=down_scale,
            )
            self.down_projection = self.fused_act_down
            self.activation_plan = None
        else:
            self.down_projection = projection(intermediate, down_weight, output, ".down", down_bias, down_scale)
            if activation == "relu2":
                self.activation_plan = hyperconnection.plan(hyperconnection.Caps(device=source.device,
                    max_tokens=source.shape[0], hidden_size=projected.shape[1]), invocation={"operation": "relu2"})
                declare(session, (self.activation_plan.request(name=name + ".relu2", prepare_call=lambda state:
                    PreparedCall(run=lambda: state.launch(projected, projected, intermediate))),))
            else:
                self.activation_plan = None

    def functional(self, *, session):
        """Keep the prepared arithmetic while allocating intermediate storage locally."""
        if self.intermediate is not None:
            self.intermediate_layout = (tuple(self.intermediate.shape), self.intermediate.stride(),
                                        self.intermediate.dtype)
            self.up_projection.functional(session=session)
            self.down_projection.functional(session=session)
            self.intermediate = None
        return self

    def __call__(self, source):
        value = self.up_projection(source)
        if self.fused_act_down is not None:
            return self.fused_act_down(value)
        intermediate = self.intermediate
        if intermediate is None:
            shape, stride, dtype = self.intermediate_layout
            intermediate = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
        intermediate.copy_(torch.relu(value).square() if self.activation == "relu2"
                           else torch.nn.functional.silu(value))
        return self.down_projection(intermediate)
