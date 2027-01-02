# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 zero-barrier non-cooperative PDL Shortcut Latent MoE routed-local component for Mistral 5."""

from __future__ import annotations

from dataclasses import dataclass, fields
import inspect
import itertools
import weakref

import torch
from b12x._lib.scratch import scratch_buffer_spec
from b12x._lib.utils.device import require_min_compute_sms
from b12x.preparation import get_active_sm_count
from b12x.decode import (
    GB202_MID_M_MAX_TOKENS,
    M5_ACTIVE_ALL,
    M5_ACTIVE_POSITIONS_I64,
    M5_ACTIVE_VALID_TOKENS_I32,
    M5_ACTIVE_VALID_TOKENS_I64,
    Mistral5CompactMoEWeights,
    compile_mistral5_routed_local_decode,
    compile_mistral5_sparse_prefill_experts,
    compile_mistral5_sparse_routed_local_decode,
    compute_mistral5_routed_scratch_layout,
    compute_mistral5_sparse_prefill_scratch_layout,
    compute_mistral5_sparse_routed_scratch_layout,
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

from hyperflare_recipes.components._cuda_device import cuda_device_context
from ignition.preparation.scratch import ScratchArena, planned_scratch
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import declare, register_finalizer

from .persistent_gdp import allocate_m5_persistent_sync, m5_compile_tokens_bucket

__all__ = [
    "M5_COMPACT_PREFILL_TUNING",
    "M5_ROUTED_LOCAL_TUNING",
    "Mistral5RoutedLocalSpec",
    "PreparedMistral5CompactPrefillExperts",
    "PreparedMistral5RoutedLocal",
    "inspect_mistral5_routed_local",
    "routed_local_min_compute_sms",
]


def _validate_reserve_sms(reserve_sms: int) -> int:
    if type(reserve_sms) is not int or reserve_sms < 0:
        raise ValueError(f"reserve_sms must be a non-negative integer, got {reserve_sms!r}")
    return reserve_sms


def _accepts_keyword(fn, name: str) -> bool:
    if fn is None:
        return False
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return any(
        p.kind == inspect.Parameter.VAR_KEYWORD or (p.name == name and p.kind != inspect.Parameter.POSITIONAL_ONLY)
        for p in sig.parameters.values()
    )


def routed_local_min_compute_sms(reserve_sms: int = 0) -> int:
    """Return the minimum compute SM floor for 0-barrier non-cooperative routed MoE kernels.

    Because every kernel in ``_mistral5_routed``, ``_mistral5_routed_sparse``, and
    ``_mistral5_prefill_sparse`` is 0-barrier non-cooperative (1-tile-per-CTA), standalone
    execution needs 1 compute SM; when overlapped with SM-resident collectives reserving
    ``reserve_sms``, the device needs at least ``1 + reserve_sms`` active compute SMs.
    """
    r = _validate_reserve_sms(reserve_sms)
    return 1 + r if r > 0 else 1

_OWNERS: weakref.WeakValueDictionary[int, "PreparedMistral5RoutedLocal"] = weakref.WeakValueDictionary()
_HANDLES = itertools.count(1)
_PREFILL_OWNERS: weakref.WeakValueDictionary[int, "PreparedMistral5CompactPrefillExperts"] = weakref.WeakValueDictionary()
_PREFILL_HANDLES = itertools.count(1)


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
    compact_w2_format: str = ""
    reserve_sms: int = 0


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
    _validate_reserve_sms(q.reserve_sms)


def _validate_c(q, c, _dev=None) -> None:
    del q
    if not isinstance(c, Mistral5RoutedLocalConfig):
        raise TypeError("config must be Mistral5RoutedLocalConfig")


M5_ROUTED_LOCAL_TUNING = TuningContract(
    component_id="decode.mistral5_routed_local",
    query_schema_version=4,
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
    compact_w2_format: str | None = None
    w1_csf_codes_off: int = 0
    w1_csf_pb_off: int = 0
    w1_csf_off_off: int = 0
    w1_csf_rec_off: int = 0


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


def _validate_compact_moe_weights(
    experts_obj: Mistral5CompactMoEWeights,
    *,
    device: torch.device,
    require_cuda: bool,
    expected_experts: int | None = None,
    expected_latent_dim: int | None = None,
) -> str | None:
    """Validate ``Mistral5CompactMoEWeights`` layout, contiguity, dtypes, and format; return error string or None."""
    experts = int(experts_obj.experts)
    latent_dim = int(experts_obj.latent_dim)
    inter_local = int(experts_obj.inter_local)
    total_n128 = int(experts_obj.total_n128)
    total_k_live = int(experts_obj.total_k_live)
    w2_format = str(experts_obj.w2_format)
    if w2_format not in ("e4m1", "e3m1"):
        return f"unsupported compact w2_format {w2_format!r} (expected 'e4m1' or 'e3m1')"
    if experts <= 0 or experts > 512:
        return f"compact MoE requires 1 <= experts <= 512, got {experts}"
    if expected_experts is not None and experts != expected_experts:
        return f"compact MoE experts={experts} disagrees with expected {expected_experts}"
    if latent_dim <= 0 or latent_dim % 128 != 0:
        return f"compact MoE requires positive latent_dim divisible by 128, got {latent_dim}"
    if expected_latent_dim is not None and latent_dim != expected_latent_dim:
        return f"compact MoE latent_dim={latent_dim} disagrees with expected {expected_latent_dim}"
    if inter_local <= 0 or inter_local > 4096 or inter_local % 128 != 0:
        return f"unsupported inter_local={inter_local} (requires 1..4096 and %128==0)"
    if total_n128 < 0 or total_k_live < 0:
        return f"compact MoE requires non-negative total_n128/total_k_live, got {total_n128}/{total_k_live}"
    expected_row_u32s = (latent_dim // 128) * (24 if w2_format == "e4m1" else 20)
    tensor_specs: tuple[tuple[str, object, torch.dtype, tuple[int, ...] | None, int | None], ...] = (
        ("w1_rp", experts_obj.w1_rp, torch.int32, (total_n128, latent_dim // 128, 4, 4, 32, 4), 6),
        ("w1_csf_storage", experts_obj.w1_csf_storage, torch.uint8, None, 1),
        ("expert_n128_off", experts_obj.expert_n128_off, torch.int32, (experts + 1,), 1),
        ("expert_k_live", experts_obj.expert_k_live, torch.int32, (experts,), 1),
        ("expert_k_off", experts_obj.expert_k_off, torch.int32, (experts + 1,), 1),
        ("w2_t", experts_obj.w2_t, torch.int32, (total_k_live, expected_row_u32s), 2),
        ("w2_s_row", experts_obj.w2_s_row, torch.uint8, (experts, latent_dim), 2),
        ("alpha1", experts_obj.alpha1, torch.float32, (experts,), 1),
        ("alpha2", experts_obj.alpha2, torch.float32, (experts,), 1),
    )
    for field_name, tensor, exp_dtype, exp_shape, exp_ndim in tensor_specs:
        if not isinstance(tensor, torch.Tensor):
            return f"compact MoE {field_name} must be a torch.Tensor"
        if require_cuda and not tensor.is_cuda:
            return f"compact MoE {field_name} must be a CUDA tensor"
        if tensor.device != device:
            return f"compact MoE {field_name} device {tensor.device} disagrees with {device}"
        if not tensor.is_contiguous():
            return f"compact MoE {field_name} must be contiguous"
        if tensor.dtype != exp_dtype:
            return f"compact MoE {field_name} dtype {tensor.dtype} disagrees with expected {exp_dtype}"
        if exp_ndim is not None and tensor.ndim != exp_ndim:
            return f"compact MoE {field_name} ndim {tensor.ndim} disagrees with expected {exp_ndim}"
        if exp_shape is not None and tuple(tensor.shape) != exp_shape:
            return f"compact MoE {field_name} shape {tuple(tensor.shape)} disagrees with expected {exp_shape}"
    return None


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
    reserve_sms: int = 0,
) -> tuple[Mistral5RoutedLocalSpec, dict[str, torch.Tensor | None]] | None:
    """Validate eligibility and extract zero-repack routed MoE weight references, or return None."""
    _validate_reserve_sms(reserve_sms)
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

    if isinstance(experts_obj, Mistral5CompactMoEWeights):
        if (
            _validate_compact_moe_weights(
                experts_obj,
                device=dev,
                require_cuda=True,
                expected_experts=experts_n,
                expected_latent_dim=latent_dim,
            )
            is not None
        ):
            return None
        top_k = int(moe_config.num_experts_per_tok)
        if top_k <= 0 or top_k > experts_n:
            return None
        try:
            active_sms = int(get_active_sm_count(dev))
        except Exception:
            return None
        if active_sms < routed_local_min_compute_sms(reserve_sms):
            return None
        compile_m = m5_compile_tokens_bucket(tokens)
        spec = Mistral5RoutedLocalSpec(
            device=dev,
            hidden_size=hidden_size,
            latent_dim=latent_dim,
            inter_local=int(experts_obj.inter_local),
            experts=experts_n,
            top_k=top_k,
            tokens=tokens,
            compile_max_tokens=compile_m,
            weight_pack=str(experts_obj.weight_pack),
            csf_inline=True,
            has_bias=biases is not None,
            bias_is_bf16=(biases is not None and biases.dtype == torch.bfloat16),
            bias_in_logit_space=bool(bias_in_logit_space),
            ascending_tie_break=bool(ascending_tie_break),
            active_mode=int(active_mode),
            routed_scale=float(moe_config.routed_scale),
            clamp_scale=float(clamp_scale),
            compact_w2_format=str(experts_obj.w2_format),
            w1_csf_codes_off=int(experts_obj.w1_csf_codes_off),
            w1_csf_pb_off=int(experts_obj.w1_csf_pb_off),
            w1_csf_off_off=int(experts_obj.w1_csf_off_off),
            w1_csf_rec_off=int(experts_obj.w1_csf_rec_off),
        )
        tensors = {
            "gate_w": gate_w,
            "router_biases": biases,
            "down_w": down_w,
            "w1_rp": experts_obj.w1_rp,
            "w1_sfb": experts_obj.w1_csf_storage,
            "alpha1": experts_obj.alpha1,
            "expert_n128_off": experts_obj.expert_n128_off,
            "expert_k_live": experts_obj.expert_k_live,
            "expert_k_off": experts_obj.expert_k_off,
            "w2_rp": experts_obj.w2_t,
            "w2_sfb": experts_obj.w2_s_row,
            "alpha2": experts_obj.alpha2,
        }
        return (spec, tensors)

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
        active_sms = int(get_active_sm_count(dev))
    except Exception:
        return None
    if active_sms < routed_local_min_compute_sms(reserve_sms):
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
    """Prepared zero-barrier non-cooperative PDL routed-local MoE (safe on low_priority side stream).

    Launches non-cooperatively (``CU_LAUNCH_ATTRIBUTE_COOPERATIVE == 0``), so per Heliopause
    policy ``cooperative_grid_policy`` stays ``None``, SM reservation is registered on
    ``ScratchArena``, and SM-partition portability is declared via :func:`require_min_compute_sms`.
    """

    cooperative_grid_policy: str | None = None

    def __init__(
        self,
        spec: Mistral5RoutedLocalSpec,
        tensors: dict[str, torch.Tensor | None],
        *,
        session,
        workspace: ScratchArena | None,
        name: str,
        reserve_sms: int = 0,
        local_sync_pool: dict[tuple, torch.Tensor] | None = None,
    ) -> None:
        _validate_reserve_sms(reserve_sms)
        resolved_reserve_sms = (
            workspace.resolve_reserve_sms(reserve_sms)
            if isinstance(workspace, ScratchArena)
            else reserve_sms
        )
        self.spec = spec
        self.device = spec.device
        self.reserve_sms = resolved_reserve_sms
        self.gate_w = tensors["gate_w"]
        self.router_biases = tensors["router_biases"]
        self.down_w = tensors["down_w"]
        self.w1_rp = tensors["w1_rp"]
        self.w1_sfb = tensors["w1_sfb"]
        self.alpha1 = tensors["alpha1"]
        self.w2_rp = tensors["w2_rp"]
        self.w2_sfb = tensors["w2_sfb"]
        self.alpha2 = tensors["alpha2"]
        self.expert_n128_off = tensors.get("expert_n128_off")
        self.expert_k_live = tensors.get("expert_k_live")
        self.expert_k_off = tensors.get("expert_k_off")
        self._is_compact = spec.compact_w2_format is not None
        for t in tensors.values():
            if isinstance(t, torch.Tensor):
                record_numeric_tensor(t)

        self.handle = next(_HANDLES)
        _OWNERS[self.handle] = self

        if self._is_compact:
            self.layout = compute_mistral5_sparse_routed_scratch_layout(
                max_tokens=spec.compile_max_tokens,
                latent_dim=spec.latent_dim,
                inter_local=spec.inter_local,
                experts=spec.experts,
                top_k=spec.top_k,
            )
        else:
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
            compact_w2_format=spec.compact_w2_format or "",
            reserve_sms=self.reserve_sms,
        )
        fixed_cfg = Mistral5RoutedLocalConfig(use_pdl=True)

        def _compile_kwargs(cfg: Mistral5RoutedLocalConfig) -> dict[str, object]:
            kw: dict[str, object] = dict(
                hidden_size=spec.hidden_size,
                latent_dim=spec.latent_dim,
                inter_local=spec.inter_local,
                experts=spec.experts,
                top_k=spec.top_k,
                max_tokens=spec.compile_max_tokens,
                weight_pack=spec.weight_pack,
                has_bias=spec.has_bias,
                bias_is_bf16=spec.bias_is_bf16,
                bias_in_logit_space=spec.bias_in_logit_space,
                ascending_tie_break=spec.ascending_tie_break,
                active_mode=spec.active_mode,
                use_pdl=bool(cfg.use_pdl),
            )
            if self._is_compact:
                kw["w2_format"] = spec.compact_w2_format
                if _accepts_keyword(compile_mistral5_sparse_routed_local_decode, "reserve_sms"):
                    kw["reserve_sms"] = self.reserve_sms
            else:
                kw["csf_inline"] = spec.csf_inline
                if _accepts_keyword(compile_mistral5_routed_local_decode, "reserve_sms"):
                    kw["reserve_sms"] = self.reserve_sms
            return kw

        def _compile_jobs(cfg: Mistral5RoutedLocalConfig, _device) -> tuple[CompileJob, ...]:
            target = (
                "b12x.decode._mistral5_routed_sparse:compile_mistral5_sparse_routed_local_decode"
                if self._is_compact
                else "b12x.decode._mistral5_routed:compile_mistral5_routed_local_decode"
            )
            return (
                CompileJob.create(
                    target,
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
            compile_fn = (
                compile_mistral5_sparse_routed_local_decode
                if self._is_compact
                else compile_mistral5_routed_local_decode
            )
            runner = compile_fn(
                int(device.ordinal),
                **_compile_kwargs(cfg),
            )
            with cuda_device_context(int(device.ordinal)):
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
        if isinstance(workspace, ScratchArena):
            workspace.register_cooperative_plan(self.plan, reserve_sms=self.reserve_sms)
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

    def min_compute_sms(self) -> int:
        return routed_local_min_compute_sms(self.reserve_sms)

    def _record_active_sm_requirement(self) -> int:
        min_sms = self.min_compute_sms()
        if self.device.type == "cuda":
            stream = torch.cuda.current_stream(self.device)
            require_min_compute_sms(
                min_sms,
                device=self.device,
                stream=stream,
                owner="PreparedMistral5RoutedLocal",
            )
        return min_sms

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
        self._record_active_sm_requirement()
        sc = self.scratch if scratch is None else scratch
        ws = self.work_scratch if work_scratch is None else work_scratch
        if ws is None:
            raise RuntimeError("PreparedMistral5RoutedLocal requires finalized work_scratch (zero allocs on side stream)")
        if self._is_compact:
            self._runner(
                shortcut_in=shortcut_in,
                valid_or_pos=valid_or_pos,
                gate_w=self.gate_w,
                router_biases=self.router_biases,
                down_w=self.down_w,
                w1_rp=self.w1_rp,
                w1_csf=self.w1_sfb,
                w1_csf_codes_off=self.spec.w1_csf_codes_off,
                w1_csf_pb_off=self.spec.w1_csf_pb_off,
                w1_csf_off_off=self.spec.w1_csf_off_off,
                w1_csf_rec_off=self.spec.w1_csf_rec_off,
                alpha1=self.alpha1,
                expert_n128_off=self.expert_n128_off,
                expert_k_live=self.expert_k_live,
                expert_k_off=self.expert_k_off,
                w2_t=self.w2_rp,
                w2_s_row=self.w2_sfb,
                alpha2=self.alpha2,
                out_latent=out_latent,
                scratch=sc,
                work_scratch=ws,
                routed_scale=self.spec.routed_scale,
                clamp_scale=self.spec.clamp_scale,
            )
            return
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


# ---------------------------------------------------------------------------
# Compact-Sparse Prefill Routed Experts (PreparedRoutedExperts drop-in)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class Mistral5CompactPrefillQuery:
    latent_dim: int
    inter_local: int
    experts: int
    top_k: int
    max_tokens: int
    w2_format: str
    weight_pack: str
    reserve_sms: int = 0


@dataclass(frozen=True, kw_only=True)
class Mistral5CompactPrefillConfig:
    enabled: bool = True


_PREFILL_KNOBS = (Knob(name="enabled", values=(True,), binding=ParameterBinding.COMPILE),)


def _encode_pq(q: Mistral5CompactPrefillQuery) -> dict[str, object]:
    return {f.name: getattr(q, f.name) for f in fields(Mistral5CompactPrefillQuery)}


def _encode_pc(c: Mistral5CompactPrefillConfig) -> dict[str, object]:
    return {"enabled": bool(c.enabled)}


def _decode_pc(p: FrozenMapping) -> Mistral5CompactPrefillConfig:
    return Mistral5CompactPrefillConfig(enabled=bool(p["enabled"]))


def _validate_pq(q, _dev=None) -> None:
    if not isinstance(q, Mistral5CompactPrefillQuery):
        raise TypeError("query must be Mistral5CompactPrefillQuery")
    _validate_reserve_sms(q.reserve_sms)


def _validate_pc(q, c, _dev=None) -> None:
    del q
    if not isinstance(c, Mistral5CompactPrefillConfig):
        raise TypeError("config must be Mistral5CompactPrefillConfig")


M5_COMPACT_PREFILL_TUNING = TuningContract(
    component_id="prefill.mistral5_compact_experts",
    query_schema_version=3,
    config_schema_version=1,
    query_fields=frozenset(f.name for f in fields(Mistral5CompactPrefillQuery)),
    config_fields=frozenset(f.name for f in fields(Mistral5CompactPrefillConfig)),
    encode_query=_encode_pq,
    encode_config=_encode_pc,
    decode_config=_decode_pc,
    validate_query=_validate_pq,
    validate_config=_validate_pc,
    default_config=lambda _q, _d=None: Mistral5CompactPrefillConfig(enabled=True),
    knobs=_PREFILL_KNOBS,
    parameters=lambda _q, _d=None: ParameterSpace.create(_PREFILL_KNOBS, values={"enabled": (True,)}),
)


@torch.library.custom_op(
    "flare::m5_compact_prefill_experts",
    mutates_args=("output", "work_scratch"),
)
def _m5_compact_prefill_experts_op(
    latent_in: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    output: torch.Tensor,
    work_scratch: torch.Tensor,
    handle: int,
) -> None:
    owner = _PREFILL_OWNERS[int(handle)]
    owner.run_eager(
        latent_in=latent_in,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        output=output,
        work_scratch=work_scratch,
    )


@_m5_compact_prefill_experts_op.register_fake
def _fake_m5_compact_prefill_experts_op(
    latent_in,
    topk_ids,
    topk_weights,
    output,
    work_scratch,
    handle,
):
    pass


class PreparedMistral5CompactPrefillExperts:
    """Drop-in ``PreparedRoutedExperts`` replacement consuming ``Mistral5CompactMoEWeights``.

    Launches non-cooperatively (``CU_LAUNCH_ATTRIBUTE_COOPERATIVE == 0``), registers its
    resolved ``reserve_sms`` budget on ``ScratchArena``, and declares SM-partition portability
    via :func:`require_min_compute_sms`.
    """

    cooperative_grid_policy: str | None = None

    def __init__(
        self,
        latent_in: torch.Tensor,
        weights: Mistral5CompactMoEWeights,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        output: torch.Tensor,
        *,
        session,
        name: str,
        workspace: ScratchArena | torch.Tensor | None,
        clamp_scale: float = 16.0,
        reserve_sms: int = 0,
    ) -> None:
        _validate_reserve_sms(reserve_sms)
        resolved_reserve_sms = (
            workspace.resolve_reserve_sms(reserve_sms)
            if isinstance(workspace, ScratchArena)
            else reserve_sms
        )
        if not isinstance(weights, Mistral5CompactMoEWeights):
            raise TypeError(f"Expected Mistral5CompactMoEWeights, got {type(weights).__name__}")
        if latent_in.ndim != 2 or latent_in.dtype != torch.bfloat16 or not latent_in.is_contiguous():
            raise ValueError("PreparedMistral5CompactPrefillExperts requires contiguous 2D BF16 latent_in")
        if output.shape != latent_in.shape or output.dtype != torch.bfloat16 or not output.is_contiguous():
            raise ValueError("PreparedMistral5CompactPrefillExperts requires matching contiguous BF16 output")
        if topk_ids.ndim != 2 or topk_ids.dtype != torch.int32 or not topk_ids.is_contiguous():
            raise ValueError("PreparedMistral5CompactPrefillExperts requires contiguous 2D int32 topk_ids")
        if topk_weights.shape != topk_ids.shape or topk_weights.dtype != torch.float32 or not topk_weights.is_contiguous():
            raise ValueError("PreparedMistral5CompactPrefillExperts requires matching contiguous FP32 topk_weights")
        compact_err = _validate_compact_moe_weights(
            weights,
            device=latent_in.device,
            require_cuda=latent_in.is_cuda,
            expected_latent_dim=int(latent_in.shape[1]),
        )
        if compact_err is not None:
            raise ValueError(f"PreparedMistral5CompactPrefillExperts: {compact_err}")
        self.device = latent_in.device
        self.reserve_sms = resolved_reserve_sms
        self.tokens = int(latent_in.shape[0])
        self.latent_dim = int(weights.latent_dim)
        self.inter_local = int(weights.inter_local)
        self.experts = int(weights.experts)
        self.top_k = int(topk_ids.shape[1])
        self.clamp_scale = float(clamp_scale)
        self.weights = weights
        self._is_tiered_routed_experts = False
        self.is_tiled_prefill = False

        self._bound_latent: torch.Tensor | None = latent_in
        self._bound_ids: torch.Tensor | None = topk_ids
        self._bound_weights: torch.Tensor | None = topk_weights
        self._bound_output: torch.Tensor | None = output
        self._output_layout: tuple[tuple[int, ...], tuple[int, ...], torch.dtype] | None = None

        for t in (
            weights.w1_rp,
            weights.w1_csf_storage,
            weights.expert_n128_off,
            weights.expert_k_live,
            weights.expert_k_off,
            weights.w2_t,
            weights.w2_s_row,
            weights.alpha1,
            weights.alpha2,
        ):
            record_numeric_tensor(t)

        self.handle = next(_PREFILL_HANDLES)
        _PREFILL_OWNERS[self.handle] = self

        self.layout = compute_mistral5_sparse_prefill_scratch_layout(
            max_tokens=self.tokens,
            latent_dim=self.latent_dim,
            inter_local=self.inter_local,
            experts=self.experts,
            top_k=self.top_k,
        )
        self.work_scratch: torch.Tensor | None = None
        self._runner = None

        query = Mistral5CompactPrefillQuery(
            latent_dim=self.latent_dim,
            inter_local=self.inter_local,
            experts=self.experts,
            top_k=self.top_k,
            max_tokens=self.tokens,
            w2_format=str(weights.w2_format),
            weight_pack=str(weights.weight_pack),
            reserve_sms=self.reserve_sms,
        )
        fixed_cfg = Mistral5CompactPrefillConfig(enabled=True)

        compile_kw = dict(
            latent_dim=self.latent_dim,
            inter_local=self.inter_local,
            experts=self.experts,
            top_k=self.top_k,
            max_tokens=self.tokens,
            w2_format=str(weights.w2_format),
            weight_pack=str(weights.weight_pack),
        )
        if _accepts_keyword(compile_mistral5_sparse_prefill_experts, "reserve_sms"):
            compile_kw["reserve_sms"] = self.reserve_sms

        def _compile_jobs(_cfg: Mistral5CompactPrefillConfig, _device) -> tuple[CompileJob, ...]:
            return (
                CompileJob.create(
                    "b12x.decode._mistral5_prefill_sparse:compile_mistral5_sparse_prefill_experts",
                    CompileJob.DEVICE_ORDINAL,
                    **compile_kw,
                ),
            )

        work_spec = scratch_buffer_spec(
            "m5_compact_prefill_work",
            nbytes=self.layout.work_bytes,
            device=self.device,
            alignment=256,
        )

        def _memory_requirements(_cfg: Mistral5CompactPrefillConfig, _device) -> MemoryRequirements:
            return MemoryRequirements(scratch=(work_spec,), persistent=())

        def _materialize(_selection, device):
            runner = compile_mistral5_sparse_prefill_experts(int(device.ordinal), **compile_kw)
            with cuda_device_context(int(device.ordinal)):
                load_programs(runner)
            return runner

        self.plan = Plan(
            contract=M5_COMPACT_PREFILL_TUNING,
            query=query,
            invocation=FrozenMapping({"max_tokens": self.tokens}),
            _compile_jobs=_compile_jobs,
            _memory_requirements=_memory_requirements,
            _materialize=_materialize,
            override=fixed_cfg,
            _device=self.device,
        )
        if isinstance(workspace, ScratchArena):
            workspace.register_cooperative_plan(self.plan, reserve_sms=self.reserve_sms)
        declare(
            session,
            (
                self.plan.request(
                    name=name,
                    prepare_call=lambda _state: PreparedCall(run=lambda: None, owners=()),
                ),
            ),
        )

        def _finalize():
            prepared = self.plan.prepared
            if prepared is None or prepared.state is None:
                from b12x.preparation.types import require_prepared

                self._runner = require_prepared(self.plan, "prefill.mistral5_compact_experts", self.device)
            else:
                self._runner = prepared.state
            specs = self.plan.scratch_specs()
            if specs and isinstance(workspace, ScratchArena):
                self.work_scratch = planned_scratch(specs, workspace)
            elif isinstance(workspace, torch.Tensor):
                if not workspace.is_contiguous():
                    raise ValueError("PreparedMistral5CompactPrefillExperts raw tensor workspace must be contiguous")
                if workspace.numel() * workspace.element_size() >= self.layout.work_bytes:
                    self.work_scratch = workspace.view(torch.uint8).reshape(-1)[: self.layout.work_bytes]
                else:
                    self.work_scratch = torch.empty((self.layout.work_bytes,), dtype=torch.uint8, device=self.device)
            else:
                self.work_scratch = torch.empty((self.layout.work_bytes,), dtype=torch.uint8, device=self.device)

        register_finalizer(session, _finalize, workspace=workspace if isinstance(workspace, ScratchArena) else None)

    def functional(self, *, session) -> "PreparedMistral5CompactPrefillExperts":
        del session
        if self._bound_output is not None:
            self._output_layout = (
                tuple(self._bound_output.shape),
                tuple(self._bound_output.stride()),
                self._bound_output.dtype,
            )
            self._bound_latent = None
            self._bound_ids = None
            self._bound_weights = None
            self._bound_output = None
        return self

    def min_compute_sms(self) -> int:
        return routed_local_min_compute_sms(self.reserve_sms)

    def _record_active_sm_requirement(self) -> int:
        min_sms = self.min_compute_sms()
        if self.device.type == "cuda":
            stream = torch.cuda.current_stream(self.device)
            require_min_compute_sms(
                min_sms,
                device=self.device,
                stream=stream,
                owner="PreparedMistral5CompactPrefillExperts",
            )
        return min_sms

    def run_eager(
        self,
        *,
        latent_in: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        output: torch.Tensor,
        work_scratch: torch.Tensor | None = None,
    ) -> None:
        if self._runner is None:
            raise RuntimeError("PreparedMistral5CompactPrefillExperts invoked before session finalization")
        self._record_active_sm_requirement()
        ws = self.work_scratch if work_scratch is None else work_scratch
        if ws is None:
            raise RuntimeError("PreparedMistral5CompactPrefillExperts requires finalized work_scratch")
        w = self.weights
        self._runner(
            latent_bf16=latent_in,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            w1_rp=w.w1_rp,
            w1_csf=w.w1_csf_storage,
            w1_csf_codes_off=w.w1_csf_codes_off,
            w1_csf_pb_off=w.w1_csf_pb_off,
            w1_csf_off_off=w.w1_csf_off_off,
            w1_csf_rec_off=w.w1_csf_rec_off,
            alpha1=w.alpha1,
            expert_n128_off=w.expert_n128_off,
            expert_k_live=w.expert_k_live,
            expert_k_off=w.expert_k_off,
            w2_t=w.w2_t,
            w2_s_row=w.w2_s_row,
            alpha2=w.alpha2,
            out_latent=output,
            work_scratch=ws,
            clamp_scale=self.clamp_scale,
        )

    def __call__(
        self,
        latent_in: torch.Tensor | None = None,
        topk_ids: torch.Tensor | None = None,
        topk_weights: torch.Tensor | None = None,
        *,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.work_scratch is None:
            raise RuntimeError("PreparedMistral5CompactPrefillExperts requires session finalization")
        lat = self._bound_latent if latent_in is None else latent_in
        ids = self._bound_ids if topk_ids is None else topk_ids
        wts = self._bound_weights if topk_weights is None else topk_weights
        assert lat is not None and ids is not None and wts is not None
        out = output
        if out is None:
            if self._bound_output is not None:
                out = self._bound_output
            else:
                assert self._output_layout is not None
                shape, stride, dtype = self._output_layout
                out = torch.empty_strided(shape, stride, dtype=dtype, device=self.device)
        _m5_compact_prefill_experts_op(lat, ids, wts, out, self.work_scratch, self.handle)
        return out
