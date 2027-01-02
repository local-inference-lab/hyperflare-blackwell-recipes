# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 zero-barrier 2-kernel PDL Latent MoE finish + WideRes/MTP component for Mistral 5."""

from __future__ import annotations

from dataclasses import dataclass, fields
import itertools
import weakref

import torch
from b12x._lib.scratch import scratch_buffer_spec
from b12x._lib.utils.device import require_min_compute_sms
from b12x.preparation import get_active_sm_count
from b12x.decode import (
    GB202_MID_M_MAX_TOKENS,
    LAMPORT_MAX_BANKS,
    M5_ACTIVE_ALL,
    M5_ACTIVE_POSITIONS_I64,
    M5_ACTIVE_VALID_TOKENS_I32,
    M5_ACTIVE_VALID_TOKENS_I64,
    M5_EPILOGUE_COMBINED_ONLY,
    M5_EPILOGUE_MTP_1STREAM,
    M5_EPILOGUE_WIDE_RES_3STREAM,
    TILE_COLS_128,
    commit_decode_channel_eager_slots,
    compile_mistral5_finish_combine_decode,
    compute_mistral5_finish_scratch_layout,
    encode_slot_mode,
    is_supported as _b12x_decode_is_supported,
    peek_decode_channel_sentinel_params,
    tile_ar_bank_geometry,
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

from .persistent_gdp import (
    allocate_m5_persistent_sync,
    check_m5_channel,
    m5_compile_tokens_bucket,
    resolve_m5_channel,
)

__all__ = [
    "M5_FINISH_TUNING",
    "Mistral5FinishSpec",
    "PreparedMistral5Finish",
    "finish_min_compute_sms",
    "inspect_mistral5_finish",
]

_OWNERS: weakref.WeakValueDictionary[int, "PreparedMistral5Finish"] = weakref.WeakValueDictionary()
_HANDLES = itertools.count(1)


@dataclass(frozen=True, kw_only=True)
class Mistral5FinishQuery:
    hidden_size: int
    latent_dim: int
    shared_inter: int
    world_size: int
    compile_max_tokens: int
    latent_transport: str
    mlp_transport: str
    fuse_shared: bool
    absorb_mwr: bool
    epilogue_mode: int
    store_streams: bool
    has_read2: bool
    emit_next_mxfp8: bool
    active_mode: int
    num_banks: int


@dataclass(frozen=True, kw_only=True)
class Mistral5FinishConfig:
    use_pdl: bool = True


_FIN_KNOBS = (Knob(name="use_pdl", values=(True, False), binding=ParameterBinding.COMPILE),)


def _encode_q(q: Mistral5FinishQuery) -> dict[str, object]:
    return {f.name: getattr(q, f.name) for f in fields(Mistral5FinishQuery)}


def _encode_c(c: Mistral5FinishConfig) -> dict[str, object]:
    return {"use_pdl": bool(c.use_pdl)}


def _decode_c(p: FrozenMapping) -> Mistral5FinishConfig:
    return Mistral5FinishConfig(use_pdl=bool(p["use_pdl"]))


def _validate_q(q, _dev=None) -> None:
    if not isinstance(q, Mistral5FinishQuery):
        raise TypeError("query must be Mistral5FinishQuery")
    if q.world_size not in (1, 2, 3, 4):
        raise ValueError(f"unsupported world_size {q.world_size}")
    if not 1 <= q.compile_max_tokens <= GB202_MID_M_MAX_TOKENS:
        raise ValueError(f"compile_max_tokens {q.compile_max_tokens} out of range")


def _validate_c(q, c, _dev=None) -> None:
    del q
    if not isinstance(c, Mistral5FinishConfig):
        raise TypeError("config must be Mistral5FinishConfig")


M5_FINISH_TUNING = TuningContract(
    component_id="decode.mistral5_finish",
    query_schema_version=1,
    config_schema_version=1,
    query_fields=frozenset(f.name for f in fields(Mistral5FinishQuery)),
    config_fields=frozenset(f.name for f in fields(Mistral5FinishConfig)),
    encode_query=_encode_q,
    encode_config=_encode_c,
    decode_config=_decode_c,
    validate_query=_validate_q,
    validate_config=_validate_c,
    default_config=lambda _q, _d=None: Mistral5FinishConfig(use_pdl=True),
    knobs=_FIN_KNOBS,
    parameters=lambda _q, _d=None: ParameterSpace.create(_FIN_KNOBS, values={"use_pdl": (True,)}),
)


@dataclass(frozen=True)
class Mistral5FinishSpec:
    device: torch.device
    hidden_size: int
    latent_dim: int
    shared_inter: int
    world_size: int
    rank: int
    tokens: int
    compile_max_tokens: int
    latent_transport: str
    mlp_transport: str
    any_rsag: bool
    num_banks: int
    fuse_shared: bool
    absorb_mwr: bool
    epilogue_mode: int
    store_streams: bool
    has_read2: bool
    emit_next_mxfp8: bool
    active_mode: int
    clamp_scale: float
    max_forget: float
    norm_eps: float


def finish_min_compute_sms(
    compile_max_tokens: int,
    rows: int,
    world_size: int,
    *,
    hidden_size: int,
    absorb_mwr: bool = False,
    ep_parts: int | None = None,
    measured_blocks_per_sm: int | None = None,
) -> int:
    """Return the minimum compute SM floor required for Mistral 5 finish combine kernels."""
    del world_size
    m = int(compile_max_tokens)
    resolved_ep_parts = (4 if m <= 16 else 1) if ep_parts is None else int(ep_parts)
    target_bpsm = 3 if absorb_mwr else (4 if m <= 4 else (3 if m <= 64 else 2))
    bpsm = max(1, target_bpsm if measured_blocks_per_sm is None else min(int(measured_blocks_per_sm), target_bpsm))
    # Match b12x.decode._mistral5_finish: both 1-kernel (absorb_mwr=True) and 2-kernel
    # (absorb_mwr=False) launchers enforce co-residency of n_up_tasks + n_ep_ctas.
    n_up_tasks = int(hidden_size) // 32
    if absorb_mwr:
        min_resident_ctas = n_up_tasks + max(1, int(rows)) * resolved_ep_parts
    else:
        min_resident_ctas = n_up_tasks + min(max(1, int(rows)) * resolved_ep_parts, 64)
    return max(1, (min_resident_ctas + bpsm - 1) // bpsm)


def inspect_mistral5_finish(
    ffn_weights,
    moe_config,
    *,
    tokens: int,
    mode: str,
    shard,
    runtime,
    device: torch.device,
    epilogue_mode: int = M5_EPILOGUE_WIDE_RES_3STREAM,
    store_streams: bool = True,
    has_read2: bool = True,
    emit_next_mxfp8: bool = False,
    active_mode: int = M5_ACTIVE_VALID_TOKENS_I32,
    allow_fuse_shared: bool = True,
    clamp_scale: float = 16.0,
    max_forget: float = 0.0,
    norm_eps: float = 1e-5,
    steering=None,
) -> tuple[Mistral5FinishSpec, dict[str, torch.Tensor | None]] | None:
    """Validate eligibility and extract zero-repack finish weights, or return None."""
    dev = torch.device(device)
    if dev.type != "cuda" or mode not in ("decode", "verify") or steering is not None:
        return None
    if not _b12x_decode_is_supported(dev):
        return None
    tokens = int(tokens)
    if tokens <= 0 or tokens > GB202_MID_M_MAX_TOKENS:
        return None
    if not bool(getattr(moe_config, "expert_latent_rms_norm", True)):
        return None
    world_size = int(getattr(shard, "world_size", 1))
    rank = int(getattr(shard, "rank", 0))
    if world_size not in (1, 2, 3, 4) or not (0 <= rank < world_size):
        return None
    if active_mode not in (
        M5_ACTIVE_ALL,
        M5_ACTIVE_VALID_TOKENS_I32,
        M5_ACTIVE_VALID_TOKENS_I64,
        M5_ACTIVE_POSITIONS_I64,
    ):
        return None
    if epilogue_mode not in (
        M5_EPILOGUE_COMBINED_ONLY,
        M5_EPILOGUE_WIDE_RES_3STREAM,
        M5_EPILOGUE_MTP_1STREAM,
    ):
        return None

    norm_w = getattr(ffn_weights, "routed_expert_norm", None)
    up_w = getattr(ffn_weights, "routed_expert_up_proj", None)
    sh = getattr(ffn_weights, "shared_experts", None)
    if not (
        isinstance(norm_w, torch.Tensor)
        and norm_w.is_cuda
        and norm_w.device == dev
        and norm_w.dtype == torch.bfloat16
        and norm_w.is_contiguous()
        and norm_w.ndim == 1
    ):
        return None
    if not (
        isinstance(up_w, torch.Tensor)
        and up_w.is_cuda
        and up_w.device == dev
        and up_w.dtype == torch.bfloat16
        and up_w.is_contiguous()
        and up_w.ndim == 2
    ):
        return None
    latent_dim = int(norm_w.shape[0])
    hidden_size, up_k_local = int(up_w.shape[0]), int(up_w.shape[1])
    if hidden_size % 512 != 0 or latent_dim % 128 != 0:
        return None
    if up_k_local * world_size != latent_dim:
        return None
    # Kernel supports up_k_local divisible by 64 (4-way K-split for %128==0, 2-way for %64==0).
    if up_k_local % 64 != 0:
        return None

    sh_w1 = None if sh is None else getattr(sh, "w1", None)
    sh_w2 = None if sh is None else getattr(sh, "w2", None)
    bf16_shared = (
        isinstance(sh_w1, torch.Tensor)
        and sh_w1.is_cuda
        and sh_w1.device == dev
        and sh_w1.dtype == torch.bfloat16
        and sh_w1.is_contiguous()
        and sh_w1.ndim == 2
        and isinstance(sh_w2, torch.Tensor)
        and sh_w2.is_cuda
        and sh_w2.device == dev
        and sh_w2.dtype == torch.bfloat16
        and sh_w2.is_contiguous()
        and sh_w2.ndim == 2
        and int(sh_w1.shape[1]) == hidden_size
        and int(sh_w2.shape[0]) == hidden_size
        and int(sh_w1.shape[0]) == int(sh_w2.shape[1])
        and int(sh_w1.shape[0]) % 128 == 0
    )
    shared_inter = int(sh_w1.shape[0]) if bf16_shared else (int(moe_config.shared_intermediate_dim) // world_size)
    compile_m = m5_compile_tokens_bucket(tokens)
    fuse_shared = bool(allow_fuse_shared and bf16_shared and compile_m <= 4)

    ch_info = check_m5_channel(
        runtime,
        world_size=world_size,
        rank=rank,
        compile_tokens=compile_m,
        hidden_size=hidden_size,
    )
    if ch_info is None:
        return None
    _tr_wo, tr_lat, tr_mlp, any_rsag, num_banks, _sp = ch_info
    try:
        active_sms = int(get_active_sm_count(dev))
    except Exception:
        return None
    if active_sms < finish_min_compute_sms(
        compile_m, tokens, world_size, hidden_size=hidden_size, absorb_mwr=False
    ):
        return None

    spec = Mistral5FinishSpec(
        device=dev,
        hidden_size=hidden_size,
        latent_dim=latent_dim,
        shared_inter=shared_inter,
        world_size=world_size,
        rank=rank,
        tokens=tokens,
        compile_max_tokens=compile_m,
        latent_transport=tr_lat,
        mlp_transport=tr_mlp,
        any_rsag=any_rsag,
        num_banks=num_banks,
        fuse_shared=fuse_shared,
        absorb_mwr=False,
        epilogue_mode=int(epilogue_mode),
        store_streams=bool(store_streams),
        has_read2=bool(has_read2),
        emit_next_mxfp8=bool(emit_next_mxfp8),
        active_mode=int(active_mode),
        clamp_scale=float(clamp_scale),
        max_forget=float(max_forget),
        norm_eps=float(norm_eps),
    )
    tensors: dict[str, torch.Tensor | None] = {
        "routed_norm_w": norm_w,
        "up_w": up_w,
        "sh_w1": sh_w1 if fuse_shared else None,
        "sh_w2": sh_w2 if fuse_shared else None,
    }
    return (spec, tensors)


@torch.library.custom_op(
    "flare::m5_finish_combine",
    mutates_args=(
        "streams_or_resid",
        "out1",
        "out2",
        "out1_fp8",
        "out1_sf_rows",
        "out1_sf_mma",
        "scratch",
        "work_scratch",
    ),
)
def _m5_finish_combine_op(
    local_latent: torch.Tensor,
    shared_local: torch.Tensor | None,
    ffn_in: torch.Tensor | None,
    valid_or_pos: torch.Tensor | None,
    streams_or_resid: torch.Tensor,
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
        local_latent=local_latent,
        shared_local=shared_local,
        ffn_in=ffn_in,
        valid_or_pos=valid_or_pos,
        streams_or_resid=streams_or_resid,
        out1=out1,
        out2=out2,
        out1_fp8=out1_fp8,
        out1_sf_rows=out1_sf_rows,
        out1_sf_mma=out1_sf_mma,
        scratch=scratch,
        work_scratch=work_scratch,
    )


@_m5_finish_combine_op.register_fake
def _fake_m5_finish_combine_op(
    local_latent,
    shared_local,
    ffn_in,
    valid_or_pos,
    streams_or_resid,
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


class PreparedMistral5Finish:
    """Prepared zero-barrier 2-kernel PDL Latent MoE finish + WideRes / MTP epilogue.

    Launches non-cooperatively (``CU_LAUNCH_ATTRIBUTE_COOPERATIVE == 0``), so per Heliopause
    policy ``cooperative_grid_policy`` stays ``None`` and SM-partition portability is declared
    via :func:`require_min_compute_sms`.
    """

    cooperative_grid_policy: str | None = None

    def __init__(
        self,
        spec: Mistral5FinishSpec,
        tensors: dict[str, torch.Tensor | None],
        *,
        write_logit: torch.Tensor | None = None,
        retention_logit: torch.Tensor | None = None,
        read_logit1: torch.Tensor | None = None,
        norm_w1: torch.Tensor | None = None,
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
        self.routed_norm_w = tensors["routed_norm_w"]
        self.up_w = tensors["up_w"]
        self.sh_w1 = tensors["sh_w1"]
        self.sh_w2 = tensors["sh_w2"]
        self.write_logit = write_logit
        self.retention_logit = retention_logit
        self.read_logit1 = read_logit1
        self.norm_w1 = norm_w1
        self.read_logit2 = read_logit2
        self.norm_w2 = norm_w2
        for t in (
            *tensors.values(),
            write_logit,
            retention_logit,
            read_logit1,
            norm_w1,
            read_logit2,
            norm_w2,
        ):
            if isinstance(t, torch.Tensor):
                record_numeric_tensor(t)

        self.handle = next(_HANDLES)
        _OWNERS[self.handle] = self

        self.layout = compute_mistral5_finish_scratch_layout(
            max_tokens=spec.compile_max_tokens,
            hidden_size=spec.hidden_size,
            latent_dim=spec.latent_dim,
            shared_inter=spec.shared_inter,
            world_size=spec.world_size,
            fuse_shared=spec.fuse_shared,
            absorb_mwr=spec.absorb_mwr,
        )
        self.scratch = allocate_m5_persistent_sync(
            "m5_finish", self.layout.sync_bytes, self.device, local_pool=local_sync_pool
        )
        self.work_scratch: torch.Tensor | None = None
        self._runner = None

        query = Mistral5FinishQuery(
            hidden_size=spec.hidden_size,
            latent_dim=spec.latent_dim,
            shared_inter=spec.shared_inter,
            world_size=spec.world_size,
            compile_max_tokens=spec.compile_max_tokens,
            latent_transport=spec.latent_transport,
            mlp_transport=spec.mlp_transport,
            fuse_shared=spec.fuse_shared,
            absorb_mwr=spec.absorb_mwr,
            epilogue_mode=spec.epilogue_mode,
            store_streams=spec.store_streams,
            has_read2=spec.has_read2,
            emit_next_mxfp8=spec.emit_next_mxfp8,
            active_mode=spec.active_mode,
            num_banks=spec.num_banks,
        )
        fixed_cfg = Mistral5FinishConfig(use_pdl=True)

        def _compile_kwargs(cfg: Mistral5FinishConfig, *, rank: int) -> dict[str, object]:
            return dict(
                hidden_size=spec.hidden_size,
                latent_dim=spec.latent_dim,
                shared_inter=spec.shared_inter,
                world_size=spec.world_size,
                rank=rank,
                max_tokens=spec.compile_max_tokens,
                latent_transport=spec.latent_transport,
                mlp_transport=spec.mlp_transport,
                fuse_shared=spec.fuse_shared,
                absorb_mwr=spec.absorb_mwr,
                epilogue_mode=spec.epilogue_mode,
                store_streams=spec.store_streams,
                has_read2=spec.has_read2,
                emit_next_mxfp8=spec.emit_next_mxfp8,
                active_mode=spec.active_mode,
                num_banks=spec.num_banks,
                use_pdl=bool(cfg.use_pdl),
            )

        def _compile_jobs(cfg: Mistral5FinishConfig, _device) -> tuple[CompileJob, ...]:
            return (
                CompileJob.create(
                    "b12x.decode._mistral5_finish:compile_mistral5_finish_combine_decode",
                    CompileJob.DEVICE_ORDINAL,
                    **_compile_kwargs(cfg, rank=0),
                ),
            )

        work_spec = scratch_buffer_spec(
            "m5_finish_work",
            nbytes=self.layout.work_bytes,
            device=self.device,
            alignment=256,
        )
        sync_key = ("decode.m5_finish_sync", self.device.index, int(self.layout.sync_bytes))

        def _memory_requirements(_cfg: Mistral5FinishConfig, _device) -> MemoryRequirements:
            return MemoryRequirements(
                scratch=(work_spec,),
                persistent=(PersistentMemory(sync_key, self.layout.sync_bytes, self.layout.sync_bytes),),
            )

        def _materialize(selection, device):
            cfg = fixed_cfg if selection is None else selection.config
            runner = compile_mistral5_finish_combine_decode(
                int(device.ordinal),
                **_compile_kwargs(cfg, rank=spec.rank),
            )
            with cuda_device_context(int(device.ordinal)):
                load_programs(runner)
            return runner

        self.plan = Plan(
            contract=M5_FINISH_TUNING,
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

                self._runner = require_prepared(self.plan, "decode.mistral5_finish", self.device)
            else:
                self._runner = prepared.state
            specs = self.plan.scratch_specs()
            if specs and isinstance(workspace, ScratchArena):
                self.work_scratch = planned_scratch(specs, workspace)
            else:
                self.work_scratch = None

        register_finalizer(session, _finalize, workspace=workspace)

    @property
    def fuse_shared(self) -> bool:
        return self.spec.fuse_shared

    def min_compute_sms(self, rows: int | None = None) -> int:
        """Return the minimum compute SM floor required for ``rows`` tokens."""
        kernel = getattr(self._runner, "kernel", None)
        ep_parts = None if kernel is None else getattr(kernel, "ep_parts", None)
        bpsm = getattr(self._runner, "measured_blocks_per_sm", None)
        return finish_min_compute_sms(
            self.spec.compile_max_tokens,
            self.spec.tokens if rows is None else int(rows),
            self.spec.world_size,
            hidden_size=self.spec.hidden_size,
            absorb_mwr=self.spec.absorb_mwr,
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
                owner="PreparedMistral5Finish",
            )
        return min_sms

    def run_eager(
        self,
        *,
        local_latent: torch.Tensor,
        shared_local: torch.Tensor | None,
        ffn_in: torch.Tensor | None,
        valid_or_pos: torch.Tensor | None,
        streams_or_resid: torch.Tensor,
        out1: torch.Tensor,
        out2: torch.Tensor | None,
        out1_fp8: torch.Tensor | None,
        out1_sf_rows: torch.Tensor | None,
        out1_sf_mma: torch.Tensor | None,
        scratch: torch.Tensor,
        work_scratch: torch.Tensor,
    ) -> None:
        if self._runner is None:
            raise RuntimeError("PreparedMistral5Finish invoked before session finalization")
        self._record_active_sm_requirement(int(local_latent.shape[0]))
        spec = self.spec
        if spec.world_size == 1:
            pt_addr = sg_addr = sp = rp = bs = ag = sm = 0
            channel = None
        else:
            channel = resolve_m5_channel(self.runtime)
            if channel is None:
                raise RuntimeError("PreparedMistral5Finish requires a live single-channel PCIeOneshotAllReduce")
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
            local_latent=local_latent,
            shared_local=None if spec.fuse_shared else shared_local,
            ffn_in=ffn_in if spec.fuse_shared else None,
            streams_or_resid=streams_or_resid,
            valid_or_pos=valid_or_pos,
            routed_norm_w=self.routed_norm_w,
            up_w=self.up_w,
            sh_w1=self.sh_w1 if spec.fuse_shared else None,
            sh_w2=self.sh_w2 if spec.fuse_shared else None,
            write_logit=self.write_logit,
            retention_logit=self.retention_logit,
            read_logit1=self.read_logit1,
            norm_w1=self.norm_w1,
            read_logit2=self.read_logit2,
            norm_w2=self.norm_w2,
            out1=out1,
            out2=out2,
            out1_fp8=out1_fp8,
            out1_sf_rows=out1_sf_rows,
            out1_sf_mma=out1_sf_mma,
            scratch=scratch,
            work_scratch=work_scratch,
            peer_table_address=int(pt_addr),
            signal_table_address=int(sg_addr),
            shard_packs=int(sp),
            region_packs=int(rp),
            bank_stride_packs=int(bs),
            ag_off_packs=int(ag),
            slot_mode=int(sm),
            clamp_scale=spec.clamp_scale,
            max_forget=spec.max_forget,
            norm_eps=spec.norm_eps,
        )
        if channel is not None:
            # Eager mode uses bank=1 (K1) and bank=2 (K2) on the same eager_slot, so
            # advancing eager_slot by count=1 toggles ping-pong cleanly for the next call.
            commit_decode_channel_eager_slots(channel, count=1)

    def __call__(
        self,
        *,
        local_latent: torch.Tensor,
        shared_local: torch.Tensor | None,
        ffn_in: torch.Tensor | None,
        valid_or_pos: torch.Tensor | None,
        streams_or_resid: torch.Tensor,
        out1: torch.Tensor,
        out2: torch.Tensor | None = None,
        mxfp8_out1=None,
    ) -> None:
        work_buf = (
            self.work_scratch
            if self.work_scratch is not None
            else torch.empty((self.layout.work_bytes,), dtype=torch.uint8, device=local_latent.device)
        )
        out1_fp8 = None if mxfp8_out1 is None else mxfp8_out1.values
        out1_sf_rows = None if mxfp8_out1 is None else mxfp8_out1.scale_rows
        out1_sf_mma = None if mxfp8_out1 is None else mxfp8_out1.scale_mma
        _m5_finish_combine_op(
            local_latent,
            None if self.spec.fuse_shared else shared_local,
            ffn_in if self.spec.fuse_shared else None,
            valid_or_pos,
            streams_or_resid,
            out1,
            out2,
            out1_fp8,
            out1_sf_rows,
            out1_sf_mma,
            self.scratch,
            work_buf,
            self.handle,
        )
