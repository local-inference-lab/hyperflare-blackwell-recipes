# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 zero-barrier GDP wo + Tile-AR_5632 + WideRes_3Stream megakernel component for Mistral 5."""

from __future__ import annotations

from dataclasses import dataclass, fields
import itertools
import weakref
from weakref import WeakKeyDictionary

import torch
from b12x._lib.scratch import scratch_buffer_spec
from b12x._lib.utils.device import require_min_compute_sms
from b12x.preparation import get_active_sm_count
from b12x.decode import (
    GB202_MID_M_MAX_TOKENS,
    LAMPORT_MAX_BANKS,
    M5_GDP_EPILOGUE_OUTPUT_ONLY,
    M5_GDP_EPILOGUE_WIDE_RES_3STREAM,
    TILE_COLS_128,
    commit_decode_channel_eager_slots,
    compile_mistral5_gdp_wo_ar_decode,
    compute_mistral5_gdp_wo_ar_scratch_layout,
    encode_slot_mode,
    is_supported as _b12x_decode_is_supported,
    peek_decode_channel_sentinel_params,
    tile_ar_bank_geometry,
)
from b12x.gemm.blockscaled._linear import MXFP8LinearWeight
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
from b12x.quantization import mxfp8

from hyperflare_recipes.components import collectives
from hyperflare_recipes.components._cuda_device import cuda_device_context
from hyperflare_recipes.components.mhc_overlap import _resolve_oneshot_channel
from ignition.preparation.persistent import active_core_storage, persistent_zeros
from ignition.preparation.scratch import ScratchArena, planned_scratch
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import declare, register_finalizer

__all__ = [
    "M5_GDP_WO_AR_TUNING",
    "Mistral5GdpWoArSpec",
    "PreparedMistral5GdpWoAr",
    "allocate_m5_persistent_sync",
    "check_m5_channel",
    "gdp_wo_ar_min_compute_sms",
    "inspect_mistral5_gdp_wo_ar",
    "m5_compile_tokens_bucket",
    "m5_transport_for_tokens",
    "resolve_m5_channel",
]

_OWNERS: weakref.WeakValueDictionary[int, "PreparedMistral5GdpWoAr"] = weakref.WeakValueDictionary()
_HANDLES = itertools.count(1)
_CORE_SYNC_SCRATCH: WeakKeyDictionary[object, dict[tuple, torch.Tensor]] = WeakKeyDictionary()


# ---------------------------------------------------------------------------
# Shared Mistral 5 decode megakernel helpers (buckets, transports, IPC, sync)
# ---------------------------------------------------------------------------


def m5_compile_tokens_bucket(tokens: int) -> int:
    """Map runtime token count to compact regime-aligned cubin capacity (1, 2, 4, 8, 16, 32, 64, 128)."""
    m = int(tokens)
    for b in (1, 2, 4, 8, 16, 32, 64, 128):
        if m <= b:
            return b
    return min(GB202_MID_M_MAX_TOKENS, m)


def m5_transport_for_tokens(compile_tokens: int, world_size: int) -> tuple[str, str, str]:
    """Return deterministic ``(tr_wo, tr_lat, tr_mlp)`` honoring the 24 KiB TP4 PCIe oneshot knee."""
    if int(world_size) == 1:
        return ("bypass", "bypass", "bypass")
    m = int(compile_tokens)
    tr_wo = "oneshot" if m <= 2 else "rsag"
    tr_lat = "oneshot" if m <= 8 else "rsag"
    tr_mlp = "oneshot" if m <= 2 else "rsag"
    return (tr_wo, tr_lat, tr_mlp)


def resolve_m5_channel(runtime):
    """Resolve the live single-channel PCIeOneshotAllReduce across eager, raw CUDA graphs, and pool.capture().

    Kept recipe-local (shared by persistent_gdp, persistent_finish, and persistent_routed)
    so Mistral 5's 3-bank Lamport tile-AR sentinel channel stays decoupled from the shared
    ``components/persistent_decode.py`` DeepSeek/Kimi ABI.
    """
    if runtime is None or collectives._roce(runtime):
        return None
    if getattr(runtime, "algorithm", None) == "oneshot" and getattr(runtime, "single_channel", False):
        prepared = getattr(runtime, "prepared_channel_for_stream", None)
        if callable(prepared):
            try:
                return prepared(None, None)
            except Exception:
                pass
    channel = _resolve_oneshot_channel(runtime)
    if channel is None:
        for_stream = getattr(runtime, "for_stream", None)
        if (
            callable(for_stream)
            and getattr(runtime, "algorithm", None) == "oneshot"
            and getattr(runtime, "single_channel", False)
        ):
            try:
                channel = for_stream()
            except Exception:
                channel = None
    return channel


def check_m5_channel(
    runtime,
    *,
    world_size: int,
    rank: int,
    compile_tokens: int,
    hidden_size: int,
) -> tuple[str, str, str, bool, int, int] | None:
    """Validate PCIe Lamport channel and return ``(tr_wo, tr_lat, tr_mlp, any_rsag, num_banks, shard_packs)``.

    Computes uniform ``any_rsag`` bank geometry across ``woAr``, ``fin K1``, and ``fin K2`` so
    mixed ``oneshot``/``rsag`` transports can never alias Lamport banks on the same channel.
    """
    tr_wo, tr_lat, tr_mlp = m5_transport_for_tokens(compile_tokens, world_size)
    any_rsag = (tr_wo == "rsag") or (tr_lat == "rsag") or (tr_mlp == "rsag")
    if world_size == 1:
        return (tr_wo, tr_lat, tr_mlp, False, 1, 0)
    if runtime is None or collectives._roce(runtime):
        return None
    channel = resolve_m5_channel(runtime)
    if channel is None:
        return None
    if int(getattr(channel, "world_size", -1)) != world_size or int(getattr(channel, "rank", -1)) != rank:
        return None
    ext = getattr(channel, "_ext", None)
    ptr = getattr(channel, "_ptr", None)
    if ext is None or ptr is None:
        return None
    try:
        state = ext._state(ptr)
    except Exception:
        return None
    if (
        getattr(state, "eager_tables", None) is None
        or getattr(state, "eager_buffer_bytes", None) is None
        or int(getattr(state, "plain_payload_ready_region_packs", 0)) <= 0
    ):
        return None
    shard_packs = int(state.eager_buffer_bytes) // 16
    if shard_packs <= 0:
        return None
    try:
        num_banks, _bs, _ag = tile_ar_bank_geometry(
            compile_tokens,
            hidden_size,
            shard_packs,
            two_shot=any_rsag,
            tile_cols=TILE_COLS_128,
            max_banks=LAMPORT_MAX_BANKS,
        )
    except Exception:
        return None
    # Require >= 3 banks so K1 (bank 1) and K2 (bank 2) stay disjoint even in eager mode (slot_mode==0)
    # and banks {1, 2, 3} remain isolated from legacy PreparedAllReduce (bank 0).
    if num_banks < 3:
        return None
    return (tr_wo, tr_lat, tr_mlp, any_rsag, int(num_banks), int(shard_packs))


def allocate_m5_persistent_sync(
    kind: str,
    sync_bytes: int,
    device: torch.device,
    *,
    local_pool: dict[tuple, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Allocate or reuse pre-zeroed persistent sync/epoch scratch isolated from ScratchArena."""
    dev = torch.device(device)
    alloc_bytes = max(256, int(sync_bytes))
    key = (dev.type, dev.index, str(kind), alloc_bytes)
    storage = active_core_storage()
    if storage is not None and dev.type == "cuda":
        by_key = _CORE_SYNC_SCRATCH.setdefault(storage, {})
        cached = by_key.get(key)
        if cached is not None:
            return cached
        buf = persistent_zeros((alloc_bytes,), torch.uint8, dev)
        by_key[key] = buf
        return buf
    if local_pool is not None and key in local_pool:
        return local_pool[key]
    buf = torch.zeros((alloc_bytes,), dtype=torch.uint8, device=dev)
    if local_pool is not None:
        local_pool[key] = buf
    return buf


# ---------------------------------------------------------------------------
# TuningContract for Mistral 5 GDP wo + AR56 + WideRes
# ---------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class Mistral5GdpWoArQuery:
    hidden_size: int
    output_dim: int
    world_size: int
    compile_max_tokens: int
    transport: str
    input_is_mxfp8: bool
    epilogue_mode: int
    store_streams: bool
    has_read2: bool
    emit_next_mxfp8: bool
    num_banks: int


@dataclass(frozen=True, kw_only=True)
class Mistral5GdpWoArConfig:
    use_pdl: bool = True


_GDP_KNOBS = (Knob(name="use_pdl", values=(True, False), binding=ParameterBinding.COMPILE),)


def _encode_gdp_query(q: Mistral5GdpWoArQuery) -> dict[str, object]:
    return {f.name: getattr(q, f.name) for f in fields(Mistral5GdpWoArQuery)}


def _encode_gdp_config(c: Mistral5GdpWoArConfig) -> dict[str, object]:
    return {"use_pdl": bool(c.use_pdl)}


def _decode_gdp_config(p: FrozenMapping) -> Mistral5GdpWoArConfig:
    return Mistral5GdpWoArConfig(use_pdl=bool(p["use_pdl"]))


def _validate_gdp_query(q, _dev=None) -> None:
    if not isinstance(q, Mistral5GdpWoArQuery):
        raise TypeError("query must be Mistral5GdpWoArQuery")
    if q.world_size not in (1, 2, 3, 4):
        raise ValueError(f"unsupported world_size {q.world_size}")
    if not 1 <= q.compile_max_tokens <= GB202_MID_M_MAX_TOKENS:
        raise ValueError(f"compile_max_tokens {q.compile_max_tokens} out of range")


def _validate_gdp_config(q, c, _dev=None) -> None:
    del q
    if not isinstance(c, Mistral5GdpWoArConfig):
        raise TypeError("config must be Mistral5GdpWoArConfig")


def _default_gdp_config(_q, _dev=None) -> Mistral5GdpWoArConfig:
    return Mistral5GdpWoArConfig(use_pdl=True)


def _gdp_param_space(_q, _dev=None) -> ParameterSpace:
    return ParameterSpace.create(_GDP_KNOBS, values={"use_pdl": (True,)})


M5_GDP_WO_AR_TUNING = TuningContract(
    component_id="decode.mistral5_gdp_wo_ar",
    query_schema_version=1,
    config_schema_version=1,
    query_fields=frozenset(f.name for f in fields(Mistral5GdpWoArQuery)),
    config_fields=frozenset(f.name for f in fields(Mistral5GdpWoArConfig)),
    encode_query=_encode_gdp_query,
    encode_config=_encode_gdp_config,
    decode_config=_decode_gdp_config,
    validate_query=_validate_gdp_query,
    validate_config=_validate_gdp_config,
    default_config=_default_gdp_config,
    knobs=_GDP_KNOBS,
    parameters=_gdp_param_space,
)


# ---------------------------------------------------------------------------
# Fail-closed Eligibility Inspection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Mistral5GdpWoArSpec:
    device: torch.device
    hidden_size: int
    output_dim: int
    world_size: int
    rank: int
    tokens: int
    compile_max_tokens: int
    transport: str
    any_rsag: bool
    num_banks: int
    input_is_mxfp8: bool
    epilogue_mode: int
    store_streams: bool
    has_read2: bool
    emit_next_mxfp8: bool
    max_forget: float
    norm_eps: float


def gdp_wo_ar_min_compute_sms(
    compile_max_tokens: int,
    rows: int,
    world_size: int,
    *,
    hidden_size: int,
    ep_parts: int | None = None,
    measured_blocks_per_sm: int | None = None,
) -> int:
    """Return the minimum compute SM floor required for the full GDP wo + AR grid."""
    del world_size
    m = int(compile_max_tokens)
    resolved_ep_parts = (4 if m <= 16 else 1) if ep_parts is None else int(ep_parts)
    target_bpsm = 4 if m <= 4 else (3 if m <= 64 else 2)
    bpsm = max(1, target_bpsm if measured_blocks_per_sm is None else min(int(measured_blocks_per_sm), target_bpsm))
    # Match b12x.decode._mistral5_gdp: grid_ctas = n_wo_tasks + min(rows * ep_parts, 64).
    n_wo_tasks = int(hidden_size) // 32
    min_resident_ctas = n_wo_tasks + min(max(1, int(rows)) * resolved_ep_parts, 64)
    return max(1, (min_resident_ctas + bpsm - 1) // bpsm)


def inspect_mistral5_gdp_wo_ar(
    gdp_weights,
    *,
    tokens: int,
    mode: str,
    shard,
    runtime,
    device: torch.device,
    input_is_mxfp8: bool,
    epilogue_mode: int = M5_GDP_EPILOGUE_WIDE_RES_3STREAM,
    store_streams: bool = True,
    has_read2: bool = False,
    emit_next_mxfp8: bool = False,
    max_forget: float = 0.0,
    norm_eps: float = 1e-5,
    steering=None,
) -> tuple[Mistral5GdpWoArSpec, torch.Tensor, torch.Tensor] | None:
    """Validate eligibility and return ``(spec, wo_w_values, wo_s_storage)`` or None."""
    dev = torch.device(device)
    if dev.type != "cuda" or mode not in ("decode", "verify") or steering is not None:
        return None
    if not _b12x_decode_is_supported(dev):
        return None
    tokens = int(tokens)
    if tokens <= 0 or tokens > GB202_MID_M_MAX_TOKENS:
        return None
    world_size = int(getattr(shard, "world_size", 1))
    rank = int(getattr(shard, "rank", 0))
    if world_size not in (1, 2, 3, 4) or not (0 <= rank < world_size):
        return None
    wo = getattr(gdp_weights, "wo", None)
    if not isinstance(wo, MXFP8LinearWeight):
        return None
    wo_w = wo.weight.values
    if (
        not isinstance(wo_w, torch.Tensor)
        or not wo_w.is_cuda
        or wo_w.device != dev
        or wo_w.dtype != torch.float8_e4m3fn
        or not wo_w.is_contiguous()
        or wo_w.ndim != 2
    ):
        return None
    hidden_size, output_dim = int(wo_w.shape[0]), int(wo_w.shape[1])
    if hidden_size % 512 != 0 or output_dim % 128 != 0:
        return None
    try:
        wo_s = mxfp8.dense_scale_storage(wo.weight.scale_mma)
    except Exception:
        return None
    if not isinstance(wo_s, torch.Tensor) or not wo_s.is_cuda or wo_s.device != dev:
        return None
    compile_m = m5_compile_tokens_bucket(tokens)
    # Native MXFP8 input path requires compile_max_tokens > 16 (matching kernel.input_is_mxfp8).
    if input_is_mxfp8 and compile_m <= 16:
        return None
    ch_info = check_m5_channel(
        runtime,
        world_size=world_size,
        rank=rank,
        compile_tokens=compile_m,
        hidden_size=hidden_size,
    )
    if ch_info is None:
        return None
    tr_wo, _tr_lat, _tr_mlp, any_rsag, num_banks, _sp = ch_info
    try:
        active_sms = int(get_active_sm_count(dev))
    except Exception:
        return None
    if active_sms < gdp_wo_ar_min_compute_sms(compile_m, tokens, world_size, hidden_size=hidden_size):
        return None
    spec = Mistral5GdpWoArSpec(
        device=dev,
        hidden_size=hidden_size,
        output_dim=output_dim,
        world_size=world_size,
        rank=rank,
        tokens=tokens,
        compile_max_tokens=compile_m,
        transport=tr_wo,
        any_rsag=any_rsag,
        num_banks=num_banks,
        input_is_mxfp8=bool(input_is_mxfp8),
        epilogue_mode=int(epilogue_mode),
        store_streams=bool(store_streams),
        has_read2=bool(has_read2),
        emit_next_mxfp8=bool(emit_next_mxfp8),
        max_forget=float(max_forget),
        norm_eps=float(norm_eps),
    )
    return (spec, wo_w, wo_s)


# ---------------------------------------------------------------------------
# Ignition AOT-traceable custom op
# ---------------------------------------------------------------------------


@torch.library.custom_op(
    "flare::m5_gdp_wo_ar",
    mutates_args=(
        "wo_local_out",
        "streams",
        "out1",
        "out2",
        "out1_fp8",
        "out1_sf_rows",
        "out1_sf_mma",
        "scratch",
        "work_scratch",
    ),
)
def _m5_gdp_wo_ar_op(
    gated: torch.Tensor,
    gated_sf: torch.Tensor | None,
    num_tokens: torch.Tensor,
    wo_local_out: torch.Tensor,
    streams: torch.Tensor,
    out1: torch.Tensor,
    out2: torch.Tensor | None,
    out1_fp8: torch.Tensor | None,
    out1_sf_rows: torch.Tensor | None,
    out1_sf_mma: torch.Tensor | None,
    scratch: torch.Tensor,
    work_scratch: torch.Tensor,
    handle: int,
) -> None:
    owner = _OWNERS[int(handle)]
    owner.run_eager(
        gated=gated,
        gated_sf=gated_sf,
        num_tokens=num_tokens,
        wo_local_out=wo_local_out,
        streams=streams,
        out1=out1,
        out2=out2,
        out1_fp8=out1_fp8,
        out1_sf_rows=out1_sf_rows,
        out1_sf_mma=out1_sf_mma,
        scratch=scratch,
        work_scratch=work_scratch,
    )


@_m5_gdp_wo_ar_op.register_fake
def _fake_m5_gdp_wo_ar_op(
    gated,
    gated_sf,
    num_tokens,
    wo_local_out,
    streams,
    out1,
    out2,
    out1_fp8,
    out1_sf_rows,
    out1_sf_mma,
    scratch,
    work_scratch,
    handle,
):
    pass


# ---------------------------------------------------------------------------
# PreparedMistral5GdpWoAr
# ---------------------------------------------------------------------------


class PreparedMistral5GdpWoAr:
    """Prepared zero-barrier SM120 GDP wo + Tile-AR_5632 + WideRes_3Stream megakernel.

    Launches non-cooperatively (``CU_LAUNCH_ATTRIBUTE_COOPERATIVE == 0``), so per Heliopause
    policy ``cooperative_grid_policy`` stays ``None`` and SM-partition portability is declared
    via :func:`require_min_compute_sms`.
    """

    cooperative_grid_policy: str | None = None

    def __init__(
        self,
        spec: Mistral5GdpWoArSpec,
        *,
        wo_w: torch.Tensor,
        wo_s: torch.Tensor,
        write_logit: torch.Tensor | None,
        retention_logit: torch.Tensor | None,
        read_logit1: torch.Tensor | None,
        norm_w1: torch.Tensor | None,
        read_logit2: torch.Tensor | None = None,
        norm_w2: torch.Tensor | None = None,
        runtime=None,
        session,
        workspace: ScratchArena | None,
        name: str,
        local_sync_pool: dict[tuple, torch.Tensor] | None = None,
    ) -> None:
        self.spec = spec
        self.device = spec.device
        self.runtime = runtime
        self.wo_w = wo_w
        self.wo_s = wo_s
        self.write_logit = write_logit
        self.retention_logit = retention_logit
        self.read_logit1 = read_logit1
        self.norm_w1 = norm_w1
        self.read_logit2 = read_logit2
        self.norm_w2 = norm_w2
        for t in (wo_w, wo_s, write_logit, retention_logit, read_logit1, norm_w1, read_logit2, norm_w2):
            if isinstance(t, torch.Tensor):
                record_numeric_tensor(t)

        self.handle = next(_HANDLES)
        _OWNERS[self.handle] = self

        self.layout = compute_mistral5_gdp_wo_ar_scratch_layout(
            max_tokens=spec.compile_max_tokens,
            hidden_size=spec.hidden_size,
        )
        self.scratch = allocate_m5_persistent_sync(
            "m5_gdp_wo_ar", self.layout.sync_bytes, self.device, local_pool=local_sync_pool
        )
        self.work_scratch: torch.Tensor | None = None
        self._runner = None

        query = Mistral5GdpWoArQuery(
            hidden_size=spec.hidden_size,
            output_dim=spec.output_dim,
            world_size=spec.world_size,
            compile_max_tokens=spec.compile_max_tokens,
            transport=spec.transport,
            input_is_mxfp8=spec.input_is_mxfp8,
            epilogue_mode=spec.epilogue_mode,
            store_streams=spec.store_streams,
            has_read2=spec.has_read2,
            emit_next_mxfp8=spec.emit_next_mxfp8,
            num_banks=spec.num_banks,
        )
        fixed_cfg = Mistral5GdpWoArConfig(use_pdl=True)

        def _compile_kwargs(cfg: Mistral5GdpWoArConfig, *, rank: int) -> dict[str, object]:
            return dict(
                hidden_size=spec.hidden_size,
                output_dim=spec.output_dim,
                world_size=spec.world_size,
                rank=rank,
                max_tokens=spec.compile_max_tokens,
                transport=spec.transport,
                input_is_mxfp8=spec.input_is_mxfp8,
                epilogue_mode=spec.epilogue_mode,
                store_streams=spec.store_streams,
                has_read2=spec.has_read2,
                emit_next_mxfp8=spec.emit_next_mxfp8,
                num_banks=spec.num_banks,
                use_pdl=bool(cfg.use_pdl),
            )

        def _compile_jobs(cfg: Mistral5GdpWoArConfig, _device) -> tuple[CompileJob, ...]:
            return (
                CompileJob.create(
                    "b12x.decode._mistral5_gdp:compile_mistral5_gdp_wo_ar_decode",
                    CompileJob.DEVICE_ORDINAL,
                    **_compile_kwargs(cfg, rank=0),
                ),
            )

        work_spec = scratch_buffer_spec(
            "m5_gdp_wo_ar_work",
            nbytes=self.layout.work_bytes,
            device=self.device,
            alignment=256,
        )
        sync_key = ("decode.m5_gdp_wo_ar_sync", self.device.index, int(self.layout.sync_bytes))

        def _memory_requirements(_cfg: Mistral5GdpWoArConfig, _device) -> MemoryRequirements:
            return MemoryRequirements(
                scratch=(work_spec,),
                persistent=(PersistentMemory(sync_key, self.layout.sync_bytes, self.layout.sync_bytes),),
            )

        def _materialize(selection, device):
            cfg = fixed_cfg if selection is None else selection.config
            runner = compile_mistral5_gdp_wo_ar_decode(
                int(device.ordinal),
                **_compile_kwargs(cfg, rank=spec.rank),
            )
            with cuda_device_context(int(device.ordinal)):
                load_programs(runner)
            return runner

        self.plan = Plan(
            contract=M5_GDP_WO_AR_TUNING,
            query=query,
            invocation=FrozenMapping({"epilogue_mode": spec.epilogue_mode}),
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

                self._runner = require_prepared(self.plan, "decode.mistral5_gdp_wo_ar", self.device)
            else:
                self._runner = prepared.state
            specs = self.plan.scratch_specs()
            if specs and isinstance(workspace, ScratchArena):
                self.work_scratch = planned_scratch(specs, workspace)
            else:
                self.work_scratch = None

        register_finalizer(session, _finalize, workspace=workspace)

    def min_compute_sms(self, rows: int | None = None) -> int:
        """Return the minimum compute SM floor required for ``rows`` tokens."""
        kernel = getattr(self._runner, "kernel", None)
        ep_parts = None if kernel is None else getattr(kernel, "ep_parts", None)
        bpsm = getattr(self._runner, "measured_blocks_per_sm", None)
        return gdp_wo_ar_min_compute_sms(
            self.spec.compile_max_tokens,
            self.spec.tokens if rows is None else int(rows),
            self.spec.world_size,
            hidden_size=self.spec.hidden_size,
            ep_parts=ep_parts,
            measured_blocks_per_sm=bpsm,
        )

    def _record_active_sm_requirement(self, rows: int) -> int:
        min_sms = self.min_compute_sms(rows)
        if self.device.type == "cuda":
            stream = torch.cuda.current_stream(self.device)
            require_min_compute_sms(
                min_sms,
                device=self.device,
                stream=stream,
                owner="PreparedMistral5GdpWoAr",
            )
        return min_sms

    def run_eager(
        self,
        *,
        gated: torch.Tensor,
        gated_sf: torch.Tensor | None,
        num_tokens: torch.Tensor,
        wo_local_out: torch.Tensor,
        streams: torch.Tensor,
        out1: torch.Tensor,
        out2: torch.Tensor | None,
        out1_fp8: torch.Tensor | None,
        out1_sf_rows: torch.Tensor | None,
        out1_sf_mma: torch.Tensor | None,
        scratch: torch.Tensor,
        work_scratch: torch.Tensor,
    ) -> None:
        if self._runner is None:
            raise RuntimeError("PreparedMistral5GdpWoAr invoked before session finalization")
        self._record_active_sm_requirement(int(gated.shape[0]))
        spec = self.spec
        if spec.world_size == 1:
            pt_addr = sg_addr = sp = rp = bs = ag = sm = 0
            channel = None
        else:
            channel = resolve_m5_channel(self.runtime)
            if channel is None:
                raise RuntimeError("PreparedMistral5GdpWoAr requires a live single-channel PCIeOneshotAllReduce")
            pt_addr, sg_addr, sp, rp, dev_sel, slot_bias = peek_decode_channel_sentinel_params(channel)
            num_banks, bs, ag = tile_ar_bank_geometry(
                spec.compile_max_tokens,
                spec.hidden_size,
                sp,
                two_shot=spec.any_rsag,
                tile_cols=TILE_COLS_128,
                max_banks=LAMPORT_MAX_BANKS,
            )
            if num_banks != spec.num_banks:
                raise RuntimeError(f"PCIe channel bank count changed from {spec.num_banks} to {num_banks}")
            sm = encode_slot_mode(dev_sel, slot_bias)
        self._runner(
            gated=gated,
            gated_sf=gated_sf,
            wo_w=self.wo_w,
            wo_s=self.wo_s,
            wo_local_out=wo_local_out,
            num_tokens=num_tokens,
            scratch=scratch,
            work_scratch=work_scratch,
            out1=out1,
            streams=streams,
            write_logit=self.write_logit,
            retention_logit=self.retention_logit,
            read_logit1=self.read_logit1,
            norm_w1=self.norm_w1,
            read_logit2=self.read_logit2,
            norm_w2=self.norm_w2,
            out2=out2,
            out1_fp8=out1_fp8,
            out1_sf_rows=out1_sf_rows,
            out1_sf_mma=out1_sf_mma,
            peer_table_address=int(pt_addr),
            signal_table_address=int(sg_addr),
            shard_packs=int(sp),
            region_packs=int(rp),
            bank_stride_packs=int(bs),
            ag_off_packs=int(ag),
            slot_mode=int(sm),
            max_forget=spec.max_forget,
            norm_eps=spec.norm_eps,
        )
        if channel is not None:
            commit_decode_channel_eager_slots(channel, count=1)

    def __call__(
        self,
        *,
        gated: torch.Tensor,
        gated_sf: torch.Tensor | None,
        num_tokens: torch.Tensor,
        wo_local_out: torch.Tensor,
        streams: torch.Tensor,
        out1: torch.Tensor,
        out2: torch.Tensor | None = None,
        mxfp8_out1=None,
    ) -> None:
        work_buf = (
            self.work_scratch
            if self.work_scratch is not None
            else torch.empty((self.layout.work_bytes,), dtype=torch.uint8, device=gated.device)
        )
        out1_fp8 = None if mxfp8_out1 is None else mxfp8_out1.values
        out1_sf_rows = None if mxfp8_out1 is None else mxfp8_out1.scale_rows
        out1_sf_mma = None if mxfp8_out1 is None else mxfp8_out1.scale_mma
        _m5_gdp_wo_ar_op(
            gated,
            gated_sf,
            num_tokens,
            wo_local_out,
            streams,
            out1,
            out2,
            out1_fp8,
            out1_sf_rows,
            out1_sf_mma,
            self.scratch,
            work_buf,
            self.handle,
        )
