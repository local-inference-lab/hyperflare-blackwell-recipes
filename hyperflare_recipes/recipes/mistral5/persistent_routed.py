# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 zero-barrier non-cooperative PDL Shortcut Latent MoE routed-local component for Mistral 5."""

from __future__ import annotations

from dataclasses import dataclass, fields
import itertools
import weakref

import torch
from b12x._lib.scratch import scratch_buffer_spec
from b12x._lib.utils.device import get_active_sm_count
from b12x.decode import (
    GB202_MID_M_MAX_TOKENS,
    M5_ACTIVE_ALL,
    M5_ACTIVE_POSITIONS_I64,
    M5_ACTIVE_VALID_TOKENS_I32,
    M5_ACTIVE_VALID_TOKENS_I64,
    compile_mistral5_routed_local_decode,
    compute_mistral5_routed_scratch_layout,
    is_supported as _b12x_decode_is_supported,
)
from b12x.preparation import (
    CompileJob,
    FrozenMapping,
    Knob,
    ParameterBinding,
    ParameterSpace,
    PreparedCall,
    TuningContract,
    load_programs,
)
from b12x.preparation.types import MemoryRequirements, PersistentMemory, Plan

from ignition.preparation.scratch import ScratchArena, planned_scratch
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import declare, register_finalizer

from .persistent_gdp import allocate_m5_persistent_sync, m5_compile_tokens_bucket

__all__ = [
    "M5_ROUTED_LOCAL_TUNING",
    "Mistral5RoutedLocalSpec",
    "PreparedMistral5RoutedLocal",
    "inspect_mistral5_routed_local",
]

_OWNERS: weakref.WeakValueDictionary[int, "PreparedMistral5RoutedLocal"] = weakref.WeakValueDictionary()
_HANDLES = itertools.count(1)


@dataclass(frozen=True, kw_only=True)
class Mistral5RoutedLocalQuery:
    hidden_size: int
    latent_dim: int
    inter_local: int
    experts: int
    top_k: int
    compile_max_tokens: int
    weight_pack: str
    csf_inline: bool
    has_bias: bool
    bias_is_bf16: bool
    bias_in_logit_space: bool
    ascending_tie_break: bool
    active_mode: int


@dataclass(frozen=True, kw_only=True)
class Mistral5RoutedLocalConfig:
    use_pdl: bool = True


_ROUTED_KNOBS = (Knob(name="use_pdl", values=(True, False), binding=ParameterBinding.COMPILE),)


def _encode_q(q: Mistral5RoutedLocalQuery) -> dict[str, object]:
    return {f.name: getattr(q, f.name) for f in fields(Mistral5RoutedLocalQuery)}


def _encode_c(c: Mistral5RoutedLocalConfig) -> dict[str, object]:
    return {"use_pdl": bool(c.use_pdl)}


def _decode_c(p: FrozenMapping) -> Mistral5RoutedLocalConfig:
    return Mistral5RoutedLocalConfig(use_pdl=bool(p["use_pdl"]))


def _validate_q(q, _dev=None) -> None:
    if not isinstance(q, Mistral5RoutedLocalQuery):
        raise TypeError("query must be Mistral5RoutedLocalQuery")
    if not 1 <= q.compile_max_tokens <= GB202_MID_M_MAX_TOKENS:
        raise ValueError(f"compile_max_tokens {q.compile_max_tokens} out of range")


def _validate_c(q, c, _dev=None) -> None:
    del q
    if not isinstance(c, Mistral5RoutedLocalConfig):
        raise TypeError("config must be Mistral5RoutedLocalConfig")


M5_ROUTED_LOCAL_TUNING = TuningContract(
    component_id="decode.mistral5_routed_local",
    query_schema_version=1,
    config_schema_version=1,
    query_fields=frozenset(f.name for f in fields(Mistral5RoutedLocalQuery)),
    config_fields=frozenset(f.name for f in fields(Mistral5RoutedLocalConfig)),
    encode_query=_encode_q,
    encode_config=_encode_c,
    decode_config=_decode_c,
    validate_query=_validate_q,
    validate_config=_validate_c,
    default_config=lambda _q, _d=None: Mistral5RoutedLocalConfig(use_pdl=True),
    knobs=_ROUTED_KNOBS,
    parameters=lambda _q, _d=None: ParameterSpace.create(_ROUTED_KNOBS, values={"use_pdl": (True,)}),
)


@dataclass(frozen=True)
class Mistral5RoutedLocalSpec:
    device: torch.device
    hidden_size: int
    latent_dim: int
    inter_local: int
    experts: int
    top_k: int
    tokens: int
    compile_max_tokens: int
    weight_pack: str
    csf_inline: bool
    has_bias: bool
    bias_is_bf16: bool
    bias_in_logit_space: bool
    ascending_tie_break: bool
    active_mode: int
    routed_scale: float
    clamp_scale: float


def _check_m5_inline_csf(
    nvfp4_csf, *, experts: int, latent_dim: int, inter_local: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor] | None:
    first_plane = getattr(nvfp4_csf, "first", None)
    second_plane = getattr(nvfp4_csf, "second", None)
    if first_plane is None or second_plane is None:
        return None
    first = getattr(first_plane, "scales", None)
    second = getattr(second_plane, "scales", None)
    if first is None or second is None:
        return None
    for payload, exp_rows, exp_cols in (
        (first, inter_local, latent_dim // 32),
        (second, latent_dim, inter_local // 32),
    ):
        st = getattr(payload, "storage", None)
        if not isinstance(st, torch.Tensor) or not st.is_cuda or st.dtype != torch.uint8:
            return None
        if st.device != device or st.ndim != 1 or not st.is_contiguous():
            return None
        if getattr(payload, "quantization", None) != "mxfp4":
            return None
        if not bool(getattr(payload, "native_codes", False)):
            return None
        if int(getattr(payload, "group_record_bytes", 0)) != 3:
            return None
        if int(getattr(payload, "sections", 0)) != 1:
            return None
        if int(getattr(payload, "rows", 0)) != exp_rows or int(getattr(payload, "columns", 0)) != exp_cols:
            return None
        if int(getattr(payload, "num_experts", 0)) != experts:
            return None
        dest = int(getattr(payload, "destination", -1))
        if dest != 3 and not (dest == 2 and exp_cols % 4 == 0):
            return None
    return (first.storage, second.storage)


def inspect_mistral5_routed_local(
    ffn_weights,
    moe_config,
    *,
    tokens: int,
    mode: str,
    device: torch.device,
    active_mode: int = M5_ACTIVE_VALID_TOKENS_I32,
    bias_in_logit_space: bool = True,
    ascending_tie_break: bool = True,
    clamp_scale: float = 16.0,
) -> tuple[Mistral5RoutedLocalSpec, dict[str, torch.Tensor | None]] | None:
    """Validate eligibility and extract zero-repack routed MoE weight references, or return None."""
    dev = torch.device(device)
    if dev.type != "cuda" or mode not in ("decode", "verify"):
        return None
    if not _b12x_decode_is_supported(dev):
        return None
    tokens = int(tokens)
    if tokens <= 0 or tokens > GB202_MID_M_MAX_TOKENS:
        return None
    if active_mode not in (
        M5_ACTIVE_ALL,
        M5_ACTIVE_VALID_TOKENS_I32,
        M5_ACTIVE_VALID_TOKENS_I64,
        M5_ACTIVE_POSITIONS_I64,
    ):
        return None

    gate_w = getattr(ffn_weights, "gate", None)
    down_w = getattr(ffn_weights, "routed_expert_down_proj", None)
    biases = getattr(ffn_weights, "router_biases", None)
    experts_obj = getattr(ffn_weights, "experts", None)
    if experts_obj is None or bool(getattr(experts_obj, "_is_offloaded_layer_scales", False)):
        return None
    if not (
        isinstance(gate_w, torch.Tensor)
        and gate_w.is_cuda
        and gate_w.device == dev
        and gate_w.dtype == torch.bfloat16
        and gate_w.is_contiguous()
        and gate_w.ndim == 2
    ):
        return None
    if not (
        isinstance(down_w, torch.Tensor)
        and down_w.is_cuda
        and down_w.device == dev
        and down_w.dtype == torch.bfloat16
        and down_w.is_contiguous()
        and down_w.ndim == 2
    ):
        return None
    experts_n, hidden_size = int(gate_w.shape[0]), int(gate_w.shape[1])
    latent_dim = int(down_w.shape[0])
    if int(down_w.shape[1]) != hidden_size:
        return None
    if hidden_size % 512 != 0 or latent_dim % 256 != 0 or experts_n <= 0 or experts_n % 16 != 0 or experts_n > 1024:
        return None
    if biases is not None:
        if not (
            isinstance(biases, torch.Tensor)
            and biases.is_cuda
            and biases.device == dev
            and biases.dtype in (torch.float32, torch.bfloat16)
            and biases.is_contiguous()
            and tuple(biases.shape) == (experts_n,)
        ):
            return None

    ei = getattr(experts_obj, "_impl", None)
    if ei is None:
        return None
    rep = getattr(ei, "representation", None)
    rv = None if rep is None else getattr(rep, "value", None)
    if rv is None:
        return None
    w1_rp = getattr(rv, "w13_rp", None)
    w2_rp = getattr(rv, "w2_rp", None)
    alpha1 = getattr(ei, "w1_alphas", None)
    alpha2 = getattr(ei, "w2_alphas", None)
    weight_pack = getattr(rv, "weight_pack", None)
    if not all(isinstance(t, torch.Tensor) and t.is_cuda and t.device == dev for t in (w1_rp, w2_rp, alpha1, alpha2)):
        return None
    if weight_pack is None:
        return None

    # Infer local intermediate width from alpha / experts_config and verify w1/w2 repacked shapes.
    inter_local = int(getattr(ei, "n_local", getattr(ei, "intermediate_size", 0)))
    if inter_local <= 0:
        # Fallback from repacked w1_rp bytes: experts * (inter_local/256) * (latent_dim/128) * 4096 * 4
        denom = experts_n * (latent_dim // 128) * 4096 * 4
        if denom > 0 and (w1_rp.numel() * w1_rp.element_size()) % denom == 0:
            inter_local = ((w1_rp.numel() * w1_rp.element_size()) // denom) * 256
    if inter_local <= 0 or inter_local % 256 != 0:
        return None

    nvfp4_csf = getattr(ei, "nvfp4_csf", None)
    csf_inline = False
    w1_sfb: torch.Tensor | None = None
    w2_sfb: torch.Tensor | None = None
    if nvfp4_csf is not None:
        csf_pair = _check_m5_inline_csf(
            nvfp4_csf,
            experts=experts_n,
            latent_dim=latent_dim,
            inter_local=inter_local,
            device=dev,
        )
        if csf_pair is None:
            return None
        w1_sfb, w2_sfb = csf_pair
        csf_inline = True
    else:
        w1_sfb = getattr(rv, "sfb13", None)
        w2_sfb = getattr(rv, "sfb2", None)
        if not (
            isinstance(w1_sfb, torch.Tensor)
            and w1_sfb.is_cuda
            and w1_sfb.device == dev
            and isinstance(w2_sfb, torch.Tensor)
            and w2_sfb.is_cuda
            and w2_sfb.device == dev
        ):
            return None

    top_k = int(moe_config.num_experts_per_tok)
    if top_k <= 0 or top_k > experts_n:
        return None
    try:
        if int(get_active_sm_count(dev)) <= 0:
            return None
    except Exception:
        return None

    compile_m = m5_compile_tokens_bucket(tokens)
    spec = Mistral5RoutedLocalSpec(
        device=dev,
        hidden_size=hidden_size,
        latent_dim=latent_dim,
        inter_local=inter_local,
        experts=experts_n,
        top_k=top_k,
        tokens=tokens,
        compile_max_tokens=compile_m,
        weight_pack=str(weight_pack),
        csf_inline=csf_inline,
        has_bias=biases is not None,
        bias_is_bf16=(biases is not None and biases.dtype == torch.bfloat16),
        bias_in_logit_space=bool(bias_in_logit_space),
        ascending_tie_break=bool(ascending_tie_break),
        active_mode=int(active_mode),
        routed_scale=float(moe_config.routed_scale),
        clamp_scale=float(clamp_scale),
    )
    tensors: dict[str, torch.Tensor | None] = {
        "gate_w": gate_w,
        "router_biases": biases,
        "down_w": down_w,
        "w1_rp": w1_rp,
        "w1_sfb": w1_sfb,
        "alpha1": alpha1,
        "w2_rp": w2_rp,
        "w2_sfb": w2_sfb,
        "alpha2": alpha2,
    }
    return (spec, tensors)


@torch.library.custom_op(
    "flare::m5_routed_local",
    mutates_args=("out_latent", "scratch", "work_scratch"),
)
def _m5_routed_local_op(
    shortcut_in: torch.Tensor,
    valid_or_pos: torch.Tensor | None,
    out_latent: torch.Tensor,
    scratch: torch.Tensor,
    work_scratch: torch.Tensor,
    handle: int,
) -> None:
    owner = _OWNERS[int(handle)]
    owner.run_eager(
        shortcut_in=shortcut_in,
        valid_or_pos=valid_or_pos,
        out_latent=out_latent,
        scratch=scratch,
        work_scratch=work_scratch,
    )


@_m5_routed_local_op.register_fake
def _fake_m5_routed_local_op(
    shortcut_in,
    valid_or_pos,
    out_latent,
    scratch,
    work_scratch,
    handle,
):
    pass


class PreparedMistral5RoutedLocal:
    """Prepared zero-barrier non-cooperative PDL routed-local MoE (safe on low_priority side stream!)."""

    def __init__(
        self,
        spec: Mistral5RoutedLocalSpec,
        tensors: dict[str, torch.Tensor | None],
        *,
        session,
        workspace: ScratchArena | None,
        name: str,
        local_sync_pool: dict[tuple, torch.Tensor] | None = None,
    ) -> None:
        self.spec = spec
        self.device = spec.device
        self.gate_w = tensors["gate_w"]
        self.router_biases = tensors["router_biases"]
        self.down_w = tensors["down_w"]
        self.w1_rp = tensors["w1_rp"]
        self.w1_sfb = tensors["w1_sfb"]
        self.alpha1 = tensors["alpha1"]
        self.w2_rp = tensors["w2_rp"]
        self.w2_sfb = tensors["w2_sfb"]
        self.alpha2 = tensors["alpha2"]
        for t in tensors.values():
            if isinstance(t, torch.Tensor):
                record_numeric_tensor(t)

        self.handle = next(_HANDLES)
        _OWNERS[self.handle] = self

        self.layout = compute_mistral5_routed_scratch_layout(
            max_tokens=spec.compile_max_tokens,
            latent_dim=spec.latent_dim,
            inter_local=spec.inter_local,
            experts=spec.experts,
            top_k=spec.top_k,
        )
        self.scratch = allocate_m5_persistent_sync(
            "m5_routed_local", self.layout.sync_bytes, self.device, local_pool=local_sync_pool
        )
        self.work_scratch: torch.Tensor | None = None
        self._runner = None

        query = Mistral5RoutedLocalQuery(
            hidden_size=spec.hidden_size,
            latent_dim=spec.latent_dim,
            inter_local=spec.inter_local,
            experts=spec.experts,
            top_k=spec.top_k,
            compile_max_tokens=spec.compile_max_tokens,
            weight_pack=spec.weight_pack,
            csf_inline=spec.csf_inline,
            has_bias=spec.has_bias,
            bias_is_bf16=spec.bias_is_bf16,
            bias_in_logit_space=spec.bias_in_logit_space,
            ascending_tie_break=spec.ascending_tie_break,
            active_mode=spec.active_mode,
        )
        fixed_cfg = Mistral5RoutedLocalConfig(use_pdl=True)

        def _compile_kwargs(cfg: Mistral5RoutedLocalConfig) -> dict[str, object]:
            return dict(
                hidden_size=spec.hidden_size,
                latent_dim=spec.latent_dim,
                inter_local=spec.inter_local,
                experts=spec.experts,
                top_k=spec.top_k,
                max_tokens=spec.compile_max_tokens,
                weight_pack=spec.weight_pack,
                csf_inline=spec.csf_inline,
                has_bias=spec.has_bias,
                bias_is_bf16=spec.bias_is_bf16,
                bias_in_logit_space=spec.bias_in_logit_space,
                ascending_tie_break=spec.ascending_tie_break,
                active_mode=spec.active_mode,
                use_pdl=bool(cfg.use_pdl),
            )

        def _compile_jobs(cfg: Mistral5RoutedLocalConfig, _device) -> tuple[CompileJob, ...]:
            return (
                CompileJob.create(
                    "b12x.decode._mistral5_routed:compile_mistral5_routed_local_decode",
                    CompileJob.DEVICE_ORDINAL,
                    **_compile_kwargs(cfg),
                ),
            )

        work_spec = scratch_buffer_spec(
            "m5_routed_work",
            nbytes=self.layout.work_bytes,
            device=self.device,
            alignment=256,
        )
        sync_key = ("decode.m5_routed_sync", self.device.index, int(self.layout.sync_bytes))

        def _memory_requirements(_cfg: Mistral5RoutedLocalConfig, _device) -> MemoryRequirements:
            return MemoryRequirements(
                scratch=(work_spec,),
                persistent=(PersistentMemory(sync_key, self.layout.sync_bytes, self.layout.sync_bytes),),
            )

        def _materialize(selection, device):
            cfg = fixed_cfg if selection is None else selection.config
            runner = compile_mistral5_routed_local_decode(
                int(device.ordinal),
                **_compile_kwargs(cfg),
            )
            load_programs(runner)
            return runner

        self.plan = Plan(
            contract=M5_ROUTED_LOCAL_TUNING,
            query=query,
            invocation=FrozenMapping({"active_mode": spec.active_mode}),
            _compile_jobs=_compile_jobs,
            _memory_requirements=_memory_requirements,
            _materialize=_materialize,
            override=fixed_cfg,
            _device=self.device,
        )
        declare(
            session,
            (
                self.plan.request(
                    name=name,
                    prepare_call=lambda _state: PreparedCall(run=lambda: None, owners=(self.scratch,)),
                ),
            ),
        )

        def _finalize():
            prepared = self.plan.prepared
            if prepared is None or prepared.state is None:
                from b12x.preparation.types import require_prepared

                self._runner = require_prepared(self.plan, "decode.mistral5_routed_local", self.device)
            else:
                self._runner = prepared.state
            specs = self.plan.scratch_specs()
            if specs and isinstance(workspace, ScratchArena):
                self.work_scratch = planned_scratch(specs, workspace)
            else:
                self.work_scratch = torch.empty((self.layout.work_bytes,), dtype=torch.uint8, device=self.device)

        register_finalizer(session, _finalize, workspace=workspace)

    def run_eager(
        self,
        *,
        shortcut_in: torch.Tensor,
        valid_or_pos: torch.Tensor | None,
        out_latent: torch.Tensor,
        scratch: torch.Tensor | None = None,
        work_scratch: torch.Tensor | None = None,
    ) -> None:
        if self._runner is None:
            raise RuntimeError("PreparedMistral5RoutedLocal invoked before session finalization")
        sc = self.scratch if scratch is None else scratch
        ws = self.work_scratch if work_scratch is None else work_scratch
        if ws is None:
            raise RuntimeError("PreparedMistral5RoutedLocal requires finalized work_scratch (zero allocs on side stream)")
        self._runner(
            shortcut_in=shortcut_in,
            valid_or_pos=valid_or_pos,
            gate_w=self.gate_w,
            router_biases=self.router_biases,
            down_w=self.down_w,
            w1_rp=self.w1_rp,
            w1_sfb=self.w1_sfb,
            alpha1=self.alpha1,
            w2_rp=self.w2_rp,
            w2_sfb=self.w2_sfb,
            alpha2=self.alpha2,
            out_latent=out_latent,
            scratch=sc,
            work_scratch=ws,
            routed_scale=self.spec.routed_scale,
            clamp_scale=self.spec.clamp_scale,
        )

    def __call__(
        self,
        *,
        shortcut_in: torch.Tensor,
        valid_or_pos: torch.Tensor | None,
        out_latent: torch.Tensor,
    ) -> torch.Tensor:
        if self.work_scratch is None:
            raise RuntimeError("PreparedMistral5RoutedLocal requires session finalization before execution")
        _m5_routed_local_op(
            shortcut_in,
            valid_or_pos,
            out_latent,
            self.scratch,
            self.work_scratch,
            self.handle,
        )
        return out_latent
