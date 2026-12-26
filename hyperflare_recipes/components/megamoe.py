# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared TP1 MXFP8/MXFP4 MegaMoE with optional fused FP8 shared experts."""

from dataclasses import dataclass
import math
from pathlib import Path
from types import SimpleNamespace
from weakref import WeakValueDictionary

import torch
import triton
from b12x._lib.compile_plan import _NATIVE_JITS, load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.program_cache import program_cache
from b12x.preparation import PreparedCall, get_active_sm_count
from b12x.preparation.types import plan_from_handle, require_prepared

from hyperflare_recipes.components.megamoe_kernel import initialize
from hyperflare_recipes.components.megamoe_kernel.inputs import _prepare_megamoe_inputs_kernel
from hyperflare_recipes.components.native_operator import native_contract, native_plan
from ignition.preparation.persistent import persistent_zeros
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.tuning import declare, register_finalizer


@dataclass(frozen=True)
class MegaMoeGeometry:
    experts: int
    capacity: int
    top_k: int
    hidden: int
    intermediate: int
    shared_experts: int
    activation: str = "swiglu"
    with_post_norm: bool = False
    tiled_weights: bool = False
    l1_only_sparse: bool = False

    @property
    def gated(self) -> bool:
        return self.activation == "swiglu"

    def __post_init__(self):
        int_values = (
            self.experts, self.capacity, self.top_k, self.hidden, self.intermediate, self.shared_experts
        )
        if (any(type(value) is not int for value in int_values)
                or min(self.experts, self.capacity, self.top_k, self.hidden, self.intermediate) <= 0
                or self.top_k > self.experts or self.hidden % 128 or self.intermediate % 128
                or self.shared_experts not in (0, 1, 2)):
            raise ValueError("MegaMoE requires positive capacities, 128-aligned widths and 0, 1, or 2 shared experts")
        if self.activation not in ("swiglu", "relu2"):
            raise ValueError(f"unsupported MegaMoE activation: {self.activation!r}")
        if (type(self.with_post_norm) is not bool or type(self.tiled_weights) is not bool
                or type(self.l1_only_sparse) is not bool):
            raise ValueError("MegaMoE with_post_norm, tiled_weights, and l1_only_sparse must be booleans")
        if self.l1_only_sparse and (
            self.gated or self.shared_experts != 0 or self.with_post_norm
            or self.hidden != 8192 or self.intermediate != 4096
            or self.top_k > 8
        ):
            raise ValueError(
                "MegaMoE l1_only_sparse requires non-gated relu2, shared_experts=0, with_post_norm=False, "
                "hidden=8192, intermediate=4096, and top_k <= 8"
            )


def _tiered_block_m(num_experts: int, num_tokens: int, num_topk: int) -> int:
    """CPU reference matching deep_gemm::tiered::tiered_block_config_for_mega_moe (TP1)."""
    expected = float(num_tokens) * num_topk / num_experts
    covered = expected + math.sqrt(expected)
    block_m = 16 if expected <= 10.0 else 32
    if expected > 24.0:
        num_blocks = math.ceil(covered / 240.0)
        if num_blocks == 1 and covered > 192.0 and num_experts < 14:
            num_blocks = 2
        for candidate in (64, 128, 192, 240):
            block_m = candidate
            if num_blocks * candidate >= covered:
                break
    return block_m


def _max_prefill_sparse_bounds(
    experts: int, capacity: int, top_k: int, *, library=None
) -> tuple[int, int]:
    """Return exact (max_blocks, max_rows) across every non-decode-sparse row count in [1, capacity]."""
    max_decode_blocks = 256
    max_blocks = max_decode_blocks
    max_rows = max_decode_blocks * 16
    for t in range(1, capacity + 1):
        bm = (
            int(library.get_block_m_for_mega_moe(1, experts, capacity, t, top_k, "fp8xfp4"))
            if library is not None
            else _tiered_block_m(experts, t, top_k)
        )
        if t <= 32 and bm <= 16:
            continue
        blocks = experts + triton.cdiv(t * top_k, bm)
        if blocks > max_blocks:
            max_blocks = blocks
        rows = blocks * bm
        if rows > max_rows:
            max_rows = rows
    return max_blocks, max_rows


class MegaMoeWorkspace:
    """Model-owned protocol storage shared only by serialized, identical geometries.

    Kernel semaphores and ring storage share one native allocation. Initialize it
    once, retain it across graph variants and layers, and expose every launch as
    a mutation. Do not give this buffer to another operator's scratch allocator.
    """

    def __init__(self, geometry, *, device, kernel_cache: Path):
        device = torch.device(device)
        with torch.cuda.device(device):
            if torch.cuda.get_device_capability() != (10, 3):
                raise ValueError("the reference MegaMoE path requires SM103")
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("MegaMoE workspace must be prepared before capture")
            self.kernel_cache = kernel_cache
            self.library = initialize(kernel_cache)
            alignment = self.library._C.get_token_alignment_for_mega_moe()
            self.geometry = MegaMoeGeometry(geometry.experts,
                triton.cdiv(geometry.capacity, alignment) * alignment, geometry.top_k,
                geometry.hidden, geometry.intermediate, geometry.shared_experts,
                activation=geometry.activation, with_post_norm=geometry.with_post_norm,
                tiled_weights=geometry.tiled_weights, l1_only_sparse=geometry.l1_only_sparse)
            g = self.geometry
            device_sms = int(get_active_sm_count(device))
            self.device_sms = device_sms
            prev_sms = self.library.get_num_sms()
            if prev_sms != device_sms:
                self.library.set_num_sms(device_sms)
            try:
                if g.with_post_norm:
                    nbytes, self.slice_inputs = self.library._C.get_symm_buffer_size_for_mega_moe(
                        1, g.experts, g.capacity, g.top_k, g.hidden, g.intermediate,
                        "fp8xfp4", g.activation, g.shared_experts, True)
                else:
                    nbytes, self.slice_inputs = self.library._C.get_symm_buffer_size_for_mega_moe(
                        1, g.experts, g.capacity, g.top_k, g.hidden, g.intermediate,
                        "fp8xfp4", g.activation, g.shared_experts)
            finally:
                if prev_sms != device_sms:
                    self.library.set_num_sms(prev_sms)
            self.buffer = persistent_zeros((nbytes,), dtype=torch.int8, device=device)
            self.views = self.slice_inputs(self.buffer)
            self.sparse_act_idx = None
            self.sparse_act_cnt = None
            self.sparse_act_val = None
            self.v_buf = None
            self.dense_act_val = None
            self.sparse_meta = None
            self.sparse_num_blocks = None
            self.sparse_tile_done = None
            self.sparse_ready_chunks = None
            self.sparse_ready_chunk_tail = None
            self.sparse_published_blocks = None
            self.sparse_task_cursor = None
            self.slot_out = None
            self.sum_sq_buf = None
            self.w2_placeholder = None
            if g.l1_only_sparse:
                from hyperflare_recipes.components.ergo_split_down import prepare as prepare_split_down

                prepare_split_down(kernel_cache, device=device)
                max_decode_blocks = 256
                max_prefill_blocks, max_prefill_rows = _max_prefill_sparse_bounds(
                    g.experts, g.capacity, g.top_k, library=self.library
                )
                buf_base = self.buffer.data_ptr()
                l2_acts, l2_acts_sf = self.views[10], self.views[11]
                l2_off = l2_acts.data_ptr() - buf_base
                l2_bytes = l2_acts.numel() * l2_acts.element_size()
                l2_sf_end = (l2_acts_sf.data_ptr() - buf_base) + l2_acts_sf.numel() * l2_acts_sf.element_size()

                v_bytes = max_decode_blocks * 16 * g.hidden * torch.int64.itemsize
                sav_bytes = max_decode_blocks * g.intermediate * 16 * torch.bfloat16.itemsize
                sai_bytes = max_decode_blocks * g.intermediate * torch.int16.itemsize
                if l2_off >= 0 and l2_off % 16 == 0 and l2_bytes >= v_bytes + sav_bytes + sai_bytes:
                    # l1_only_sparse never uses DeepGEMM's L2 ring; alias decode sparse buffers onto it.
                    o0 = l2_off
                    o1 = o0 + v_bytes
                    o2 = o1 + sav_bytes
                    o3 = o2 + sai_bytes
                    self.v_buf = self.buffer[o0:o1].view(torch.int64).view(max_decode_blocks, 16, g.hidden)
                    self.sparse_act_val = self.buffer[o1:o2].view(torch.bfloat16).view(max_decode_blocks, g.intermediate, 16)
                    self.sparse_act_idx = self.buffer[o2:o3].view(torch.int16).view(max_decode_blocks, g.intermediate)
                elif l2_off >= 0 and l2_off % 16 == 0 and l2_bytes >= sav_bytes + sai_bytes:
                    # Retain L2 aliasing for sparse_act_val/idx when the larger int64 Q31.32 v_buf overflows l2_acts.
                    o1 = l2_off
                    o2 = o1 + sav_bytes
                    o3 = o2 + sai_bytes
                    self.sparse_act_val = self.buffer[o1:o2].view(torch.bfloat16).view(max_decode_blocks, g.intermediate, 16)
                    self.sparse_act_idx = self.buffer[o2:o3].view(torch.int16).view(max_decode_blocks, g.intermediate)
                    self.v_buf = persistent_zeros((max_decode_blocks, 16, g.hidden), dtype=torch.int64, device=device)
                else:
                    self.sparse_act_idx = persistent_zeros((max_decode_blocks, g.intermediate), dtype=torch.int16, device=device)
                    self.sparse_act_val = persistent_zeros((max_decode_blocks, g.intermediate, 16), dtype=torch.bfloat16, device=device)
                    self.v_buf = persistent_zeros((max_decode_blocks, 16, g.hidden), dtype=torch.int64, device=device)

                self.sparse_act_cnt = persistent_zeros((max_decode_blocks, g.intermediate // 128), dtype=torch.int32, device=device)
                self.dense_act_val = persistent_zeros((max_prefill_rows, g.intermediate), dtype=torch.bfloat16, device=device)
                self.sparse_meta = persistent_zeros((max_prefill_blocks, 258), dtype=torch.int32, device=device)
                self.sparse_num_blocks = persistent_zeros((1,), dtype=torch.int32, device=device)
                self.sparse_tile_done = persistent_zeros((max_decode_blocks,), dtype=torch.int32, device=device)
                self.sparse_ready_chunks = persistent_zeros((16384,), dtype=torch.int32, device=device)
                self.sparse_ready_chunk_tail = persistent_zeros((1,), dtype=torch.int32, device=device)
                self.sparse_published_blocks = persistent_zeros((1,), dtype=torch.int32, device=device)
                self.sparse_task_cursor = persistent_zeros((1,), dtype=torch.int32, device=device)

                combine_bytes = g.capacity * g.top_k * g.hidden * torch.bfloat16.itemsize
                if l2_sf_end >= 0 and l2_sf_end % 16 == 0 and l2_sf_end + combine_bytes == nbytes:
                    # l1_only_sparse skips DeepGEMM's combine pass; alias slot_out onto combine_token_buffer.
                    self.slot_out = self.buffer[l2_sf_end:nbytes].view(torch.bfloat16).view(g.capacity, g.top_k, g.hidden)
                else:
                    self.slot_out = persistent_zeros((g.capacity, g.top_k, g.hidden), dtype=torch.bfloat16, device=device)

                self.sum_sq_buf = persistent_zeros((g.capacity, g.top_k), dtype=torch.float32, device=device)
                self.w2_placeholder = persistent_zeros((1, g.hidden, g.intermediate // 2), dtype=torch.int8, device=device)
                record_numeric_tensor(self.w2_placeholder)


class _LocalRank:
    """Rank metadata for DeepGEMM's single-device launch wrapper."""

    @staticmethod
    def rank():
        return 0


@dataclass(frozen=True)
class MegaMoeQuery:
    rows: int
    experts: int
    capacity: int
    top_k: int
    hidden: int
    intermediate: int
    shared_experts: int
    x_sf_stride: tuple
    shared_sf_stride: tuple
    shared_block_m: int
    clamp: float
    host_rows: int = 0
    host_lane_clusters: int = 0
    host_shared_first: bool = False
    indirection: bool = False
    hbm_slots: int = 0
    compute_sm_count: int = 0
    activation: str = "swiglu"
    with_post_norm: bool = False
    post_norm_eps: float = 1e-12
    tiled_weights: bool = False
    l1_only_sparse: bool = False
    prefill_block_m: int = 16

    def __post_init__(self):
        object.__setattr__(self, "x_sf_stride", tuple(self.x_sf_stride))
        object.__setattr__(self, "shared_sf_stride", tuple(self.shared_sf_stride))


def _validate_inputs(source, ids, probabilities, padding, geometry, device, rows):
    if (source.dtype != torch.bfloat16 or source.shape != (rows, geometry.hidden)
            or not 0 < rows <= geometry.capacity or not source.is_contiguous()
            or ids.shape != (rows, geometry.top_k) or ids.dtype != torch.int32 or not ids.is_contiguous()
            or probabilities.shape != ids.shape or probabilities.dtype != torch.float32
            or not probabilities.is_contiguous() or padding.shape != (rows,)
            or padding.dtype != torch.bool or not padding.is_contiguous()):
        raise ValueError("MegaMoE requires the prepared contiguous BF16 source, int32 routes, FP32 weights and boolean padding")
    if any(t.device != device for t in (source, ids, probabilities, padding)):
        raise ValueError("MegaMoE operands and workspace must share one CUDA device")


def _validate_weights(weights, geometry, *, shared, count=None, csf=False, l1_only=False):
    g = geometry
    prefix = () if shared else (g.experts if count is None else count,)
    values_dtype = torch.float8_e4m3fn if shared else torch.int8
    divisor = 1 if shared else 2
    inter = g.intermediate * g.shared_experts if shared else g.intermediate
    l1_rows = 2 * inter if g.gated else inter
    planes = ((weights.gate_up, l1_rows, g.hidden),) if l1_only else (
        (weights.gate_up, l1_rows, g.hidden),
        (weights.down, g.hidden, inter),
    )
    for (values, scales), rows, columns in planes:
        if values.shape != (*prefix, rows, columns // divisor) or values.dtype != values_dtype or not values.is_contiguous():
            raise ValueError("MegaMoE weights require matching packed values and MN-major UTCCP scales")
        if csf and not shared:
            if scales.numel() != 0 or scales.dtype != torch.int32:
                raise ValueError("MegaMoE inline-CSF weights require empty int32 scale placeholders")
            continue
        sf_columns = columns // 128
        scale_stride = (1, rows) if shared else (rows * sf_columns, 1, rows)
        if scales.shape != (*prefix, rows, sf_columns) or scales.dtype != torch.int32 or scales.stride() != scale_stride:
            raise ValueError("MegaMoE weights require matching packed values and MN-major UTCCP scales")


def _stage_constants(q):
    return (q.hidden, 1, q.hidden, 1, *q.x_sf_stride, *q.shared_sf_stride,
            q.top_k, 1, q.top_k, 1, 1, q.top_k, 1, q.top_k, 1,
            q.rows, q.hidden, q.top_k, 8 if q.rows >= 64 else 1,
            128, 32, triton.next_power_of_2(q.top_k), q.shared_block_m, True)


_NATIVE_JITS.add(_prepare_megamoe_inputs_kernel)


@program_cache(scope="preparation")
def compile_inputs(payload, ordinal):
    q = MegaMoeQuery(**dict(payload))
    with torch.cuda.device(ordinal):
        return _prepare_megamoe_inputs_kernel.warmup(
            torch.bfloat16, torch.float8_e4m3fn, torch.int32,
            torch.int32 if q.shared_experts else None, torch.int32, torch.float32,
            torch.bool, torch.int64, torch.float32, *_stage_constants(q),
            grid=(1, 1, 1), num_warps=4)


CONTRACT = native_contract(component_id="flare.megamoe.tp1_mxfp8_mxfp4",
                           query_type=MegaMoeQuery, tactics=lambda query: (None,))


class _State:
    def __init__(self, query, workspace):
        self.query, self.workspace = query, workspace
        self.mover_binding = None
        if query.indirection:
            from hyperflare_recipes.components.sm103_mover_kernel import prepare as prepare_mover
            self.mover_binding = prepare_mover(workspace.kernel_cache)
        self.stager = load_programs(compile_inputs(CONTRACT.encode_query(query), workspace.buffer.device.index))

    def run(self, source, ids, probabilities, padding, matrices, output, buffer, control=None, descriptors=None,
            live_slot_map=None, layer_epoch=None, predictor_binding=None,
            base_control=None, staged_mask=None, staged_min_cold=0,
            staged_req_seq=None, staged_queue_header=None, staged_compact=0,
            post_expert_norm_weight=None):
        q = self.query
        x, sf, out_ids, out_weights, _, shared_sf, *_ = self.workspace.slice_inputs(buffer)
        self.stager[(triton.cdiv(q.rows, 8 if q.rows >= 64 else 1), q.hidden // 128, 1)](
            source, x, sf, shared_sf if q.shared_experts else None,
            ids, probabilities, padding, out_ids, out_weights, *_stage_constants(q))
        self.run_encoded(matrices, output, buffer, control, descriptors, live_slot_map, layer_epoch,
                         predictor_binding, base_control, staged_mask, staged_min_cold,
                         staged_req_seq, staged_queue_header, staged_compact,
                         post_expert_norm_weight=post_expert_norm_weight)

    def run_encoded(self, matrices, output, buffer, control=None, descriptors=None,
                    live_slot_map=None, layer_epoch=None, predictor_binding=None,
                    base_control=None, staged_mask=None, staged_min_cold=0,
                    staged_req_seq=None, staged_queue_header=None, staged_compact=0,
                    layer_entered=False, post_expert_norm_weight=None):
        q = self.query
        shared_gate = tuple(matrices[4:6]) if q.shared_experts else None
        shared_down = tuple(matrices[6:8]) if q.shared_experts else None
        if q.indirection and not layer_entered:
            if live_slot_map is None or layer_epoch is None or control is None:
                raise ValueError("indirection MegaMoE requires live_slot_map, layer_epoch and control buffers")
            if staged_mask is not None:
                if base_control is None or len(matrices) < 4:
                    raise ValueError("staged indirection MegaMoE requires base_control and four staged planes")
                mask_limit = min(int(staged_mask.numel()), q.experts)
                if staged_req_seq is not None and staged_queue_header is not None:
                    self.mover_binding.launch_layer_enter_staged_worker(
                        live_slot_map, base_control, control, layer_epoch, staged_mask,
                        matrices[-4], matrices[-3], matrices[-2], matrices[-1],
                        q.experts, mask_limit, staged_min_cold,
                        staged_queue_header, staged_req_seq, staged_compact,
                    )
                else:
                    self.mover_binding.launch_layer_enter_staged(
                        live_slot_map, base_control, control, layer_epoch, staged_mask,
                        matrices[-4], matrices[-3], matrices[-2], matrices[-1],
                        q.experts, mask_limit, staged_min_cold, staged_compact,
                    )
            elif predictor_binding is not None:
                views = self.workspace.slice_inputs(buffer)
                self.mover_binding.launch_layer_enter_predict(
                    live_slot_map, control, layer_epoch, views[2], q.rows, q.top_k, q.experts,
                    predictor_binding.state, predictor_binding.queue_header, predictor_binding.queue_ring,
                    predictor_binding.metrics_ptr, predictor_binding.metrics_count,
                )
            else:
                self.mover_binding.launch_layer_enter(live_slot_map, control, layer_epoch, q.experts)
        binding = SimpleNamespace(buffer=buffer, handle=SimpleNamespace(buffer_ptrs=[buffer.data_ptr()]),
            group=_LocalRank(), num_max_tokens_per_rank=q.capacity, num_experts=q.experts, num_topk=q.top_k)
        lib = self.workspace.library
        device_sms = self.workspace.device_sms
        prev_sms = lib.get_num_sms()
        effective_sms = q.compute_sm_count if q.compute_sm_count > 0 else prev_sms
        if prev_sms != device_sms:
            lib.set_num_sms(device_sms)
        extra_kwargs = {}
        if q.with_post_norm:
            extra_kwargs["post_expert_norm_weight"] = post_expert_norm_weight
            extra_kwargs["post_norm_eps"] = q.post_norm_eps
        if q.tiled_weights:
            extra_kwargs["tiled_weights"] = True
        ws = self.workspace
        use_sparse_decode = q.l1_only_sparse and q.rows <= 32 and q.prefill_block_m <= 16
        use_pdl_decode = (
            use_sparse_decode
            and q.rows >= 2
            and device_sms >= 152
            and q.compute_sm_count == 0
        )
        l1_num_sms = 80 if use_pdl_decode else (effective_sms if 0 < effective_sms < device_sms else 0)
        if q.l1_only_sparse:
            extra_kwargs["l1_only_sparse"] = True
            if use_sparse_decode:
                max_b = min(q.rows * q.top_k, 256)
                extra_kwargs["sparse_act_idx"] = ws.sparse_act_idx[:max_b]
                extra_kwargs["sparse_act_cnt"] = ws.sparse_act_cnt[:max_b]
                extra_kwargs["sparse_act_val"] = ws.sparse_act_val[:max_b]
                extra_kwargs["sparse_block_meta"] = ws.sparse_meta[:max_b]
                extra_kwargs["sparse_num_blocks"] = ws.sparse_num_blocks
                if use_pdl_decode:
                    extra_kwargs["sparse_tile_done"] = ws.sparse_tile_done[:max_b]
                    extra_kwargs["sparse_ready_chunks"] = ws.sparse_ready_chunks
                    extra_kwargs["sparse_ready_chunk_tail"] = ws.sparse_ready_chunk_tail
                    extra_kwargs["sparse_published_blocks"] = ws.sparse_published_blocks
            else:
                max_pb = q.experts + triton.cdiv(q.rows * q.top_k, q.prefill_block_m)
                if max_pb > ws.sparse_meta.shape[0]:
                    raise ValueError(
                        f"MegaMoE prefill requires {max_pb} sparse blocks (rows={q.rows}, block_m={q.prefill_block_m}) "
                        f"but workspace sparse_meta holds {ws.sparse_meta.shape[0]}"
                    )
                if max_pb * q.prefill_block_m > ws.dense_act_val.shape[0]:
                    raise ValueError(
                        f"MegaMoE prefill requires {max_pb * q.prefill_block_m} dense activation rows "
                        f"but workspace dense_act_val holds {ws.dense_act_val.shape[0]}"
                    )
                extra_kwargs["sparse_act_val"] = ws.dense_act_val
                extra_kwargs["sparse_block_meta"] = ws.sparse_meta[:max_pb]
                extra_kwargs["sparse_num_blocks"] = ws.sparse_num_blocks
        try:
            lib.fp8_fp4_mega_moe_tiered(
                output, tuple(matrices[:2]), tuple(matrices[2:4]), binding,
                shared_l1_weights=shared_gate, shared_l2_weights=shared_down,
                control=control, host_rows=q.host_rows,
                hbm_slots=q.hbm_slots if q.indirection else -1,
                recipe=(1, 1, 32), activation=q.activation, activation_clamp=q.clamp,
                fast_math=True, shared_first=q.host_shared_first,
                num_sms=l1_num_sms,
                **extra_kwargs)
        finally:
            if prev_sms != device_sms:
                lib.set_num_sms(prev_sms)
        if q.l1_only_sparse:
            from hyperflare_recipes.components.ergo_split_down import _require_module

            w_hbm, w_host, down_slot_map, s_base, s_delta, post_norm_bf16 = matrices[-6:]
            _, _, topk_idx_all, topk_weights_all, *_ = ws.views
            topk_idx = topk_idx_all[:q.rows]
            topk_weights = topk_weights_all[:q.rows]
            mod = _require_module()
            if use_sparse_decode:
                max_b = min(q.rows * q.top_k, 256)
                if use_pdl_decode:
                    mod.run_sparse_down_decode_pdl(
                        w_hbm,
                        w_host,
                        down_slot_map,
                        s_base,
                        s_delta,
                        ws.sparse_act_idx[:max_b],
                        ws.sparse_act_cnt[:max_b],
                        ws.sparse_act_val[:max_b],
                        ws.sparse_meta[:max_b],
                        ws.sparse_num_blocks,
                        ws.sparse_tile_done[:max_b],
                        ws.sparse_ready_chunks,
                        ws.sparse_ready_chunk_tail,
                        ws.sparse_published_blocks,
                        ws.sparse_task_cursor,
                        post_norm_bf16,
                        topk_idx,
                        topk_weights,
                        ws.v_buf[:max_b],
                        ws.slot_out[:q.rows],
                        None,
                        output,
                        device_sms * 8,
                        q.post_norm_eps,
                    )
                else:
                    mod.run_sparse_down_decode(
                        w_hbm,
                        w_host,
                        down_slot_map,
                        s_base,
                        s_delta,
                        ws.sparse_act_idx[:max_b],
                        ws.sparse_act_cnt[:max_b],
                        ws.sparse_act_val[:max_b],
                        ws.sparse_meta[:max_b],
                        ws.sparse_num_blocks,
                        post_norm_bf16,
                        topk_idx,
                        topk_weights,
                        ws.v_buf[:max_b],
                        ws.slot_out[:q.rows],
                        None,
                        output,
                        q.intermediate // 128,
                        q.post_norm_eps,
                    )
            else:
                mod.run_prefill_down(
                    w_hbm,
                    w_host,
                    down_slot_map,
                    s_base,
                    s_delta,
                    ws.dense_act_val,
                    ws.sparse_meta[:max_pb],
                    ws.sparse_num_blocks,
                    post_norm_bf16,
                    topk_idx,
                    topk_weights,
                    ws.slot_out[:q.rows],
                    ws.sum_sq_buf[:q.rows],
                    None,
                    output,
                    q.prefill_block_m,
                    q.post_norm_eps,
                    ws.v_buf.view(torch.float32),
                )


_DYNAMIC_TIERS: WeakValueDictionary = WeakValueDictionary()


@torch.library.custom_op("flare::megamoe", mutates_args=("output", "workspace", "control", "descriptors", "layer_epoch"))
def _run(source: torch.Tensor, ids: torch.Tensor, probabilities: torch.Tensor,
         padding: torch.Tensor, matrices: list[torch.Tensor], output: torch.Tensor,
         workspace: torch.Tensor, control: torch.Tensor | None, descriptors: torch.Tensor | None,
         live_slot_map: torch.Tensor | None, layer_epoch: torch.Tensor | None, handle: int,
         base_control: torch.Tensor | None = None, staged_mask: torch.Tensor | None = None,
         staged_min_cold: int = 0, staged_req_seq: torch.Tensor | None = None,
         staged_queue_header: torch.Tensor | None = None, staged_compact: int = 0,
         post_expert_norm_weight: torch.Tensor | None = None) -> None:
    plan = plan_from_handle(handle)
    host_tier = _DYNAMIC_TIERS.get(handle)
    require_prepared(plan, plan.component_id, source.device).run(
        source, ids, probabilities, padding, matrices, output, workspace, control, descriptors,
        live_slot_map, layer_epoch, getattr(host_tier, "predictor_binding", None),
        base_control, staged_mask, staged_min_cold, staged_req_seq, staged_queue_header, staged_compact,
        post_expert_norm_weight=post_expert_norm_weight)


@_run.register_fake
def _run_fake(source, ids, probabilities, padding, matrices, output, workspace, control, descriptors,
              live_slot_map, layer_epoch, handle, base_control=None, staged_mask=None, staged_min_cold=0,
              staged_req_seq=None, staged_queue_header=None, staged_compact=0,
              post_expert_norm_weight=None):
    pass


@torch.library.custom_op("flare::sm103_layer_enter_snapshot", mutates_args=("control", "layer_epoch"))
def _layer_enter_snapshot_op(
    source: torch.Tensor,
    control: torch.Tensor,
    live_slot_map: torch.Tensor,
    layer_epoch: torch.Tensor,
    handle: int,
) -> None:
    plan = plan_from_handle(handle)
    state = require_prepared(plan, plan.component_id, source.device)
    if state.mover_binding is not None:
        state.mover_binding.launch_layer_enter_snapshot(
            live_slot_map, control, layer_epoch, plan.query.experts,
        )


@_layer_enter_snapshot_op.register_fake
def _layer_enter_snapshot_op_fake(source, control, live_slot_map, layer_epoch, handle):
    pass


@torch.library.custom_op("flare::sm103_predict_only", mutates_args=("queue_header",))
def _predict_only_op(
    ids: torch.Tensor,
    live_slot_map: torch.Tensor,
    queue_header: torch.Tensor,
    handle: int,
    aux_stream: int,
) -> None:
    plan = plan_from_handle(handle)
    state = require_prepared(plan, plan.component_id, ids.device)
    host_tier = _DYNAMIC_TIERS.get(handle)
    pb = getattr(host_tier, "predictor_binding", None)
    if state.mover_binding is None or pb is None:
        return
    q = plan.query
    main = torch.cuda.current_stream(ids.device)
    auxiliary = torch.cuda.ExternalStream(aux_stream, device=ids.device)
    auxiliary.wait_stream(main)
    with torch.cuda.stream(auxiliary):
        state.mover_binding.launch_predict_only(
            live_slot_map, ids, q.rows, q.top_k, q.experts,
            pb.state, queue_header, pb.queue_ring,
            pb.metrics_ptr, pb.metrics_count,
        )


@_predict_only_op.register_fake
def _predict_only_op_fake(ids, live_slot_map, queue_header, handle, aux_stream):
    pass


@torch.library.custom_op("flare::megamoe_encoded", mutates_args=("output", "workspace", "control", "descriptors", "layer_epoch"))
def _run_encoded(source: torch.Tensor, encoded: list[torch.Tensor], matrices: list[torch.Tensor], output: torch.Tensor,
                 workspace: torch.Tensor, control: torch.Tensor | None,
                 descriptors: torch.Tensor | None, live_slot_map: torch.Tensor | None,
                 layer_epoch: torch.Tensor | None, handle: int,
                 base_control: torch.Tensor | None = None, staged_mask: torch.Tensor | None = None,
                 staged_min_cold: int = 0, staged_req_seq: torch.Tensor | None = None,
                 staged_queue_header: torch.Tensor | None = None, staged_compact: int = 0,
                 layer_entered: bool = False,
                 post_expert_norm_weight: torch.Tensor | None = None) -> None:
    plan = plan_from_handle(handle)
    state = require_prepared(plan, plan.component_id, source.device)
    views = state.workspace.slice_inputs(workspace)
    rows = plan.query.rows
    if len(encoded) != 4 or any(
            actual.data_ptr() != expected.data_ptr() or actual.shape != expected[:rows].shape
            or actual.stride() != expected.stride() or actual.dtype != expected.dtype
            for actual, expected in zip(encoded, views[:4])):
        raise ValueError("encoded MegaMoE inputs must alias the prepared activation, scale and route views")
    host_tier = _DYNAMIC_TIERS.get(handle)
    state.run_encoded(matrices, output, workspace, control, descriptors, live_slot_map, layer_epoch,
                      getattr(host_tier, "predictor_binding", None),
                      base_control, staged_mask, staged_min_cold, staged_req_seq, staged_queue_header,
                      staged_compact, layer_entered=layer_entered,
                      post_expert_norm_weight=post_expert_norm_weight)


@_run_encoded.register_fake
def _run_encoded_fake(source, encoded, matrices, output, workspace, control, descriptors,
                      live_slot_map, layer_epoch, handle, base_control=None, staged_mask=None, staged_min_cold=0,
                      staged_req_seq=None, staged_queue_header=None, staged_compact=0, layer_entered=False,
                      post_expert_norm_weight=None):
    pass


class PreparedMegaMoe:
    """Declare fused expert execution with compiler-visible weights and protocol storage."""

    def __init__(self, source, ids, probabilities, padding, routed, shared, *,
                 workspace: MegaMoeWorkspace, clamp: float = float("inf"), session, name, host_tier=None,
                 host_shared_first: bool = False, compute_sm_count: int = 0,
                 csf_scales=None, csf_desc=None, csf_control=None,
                 post_expert_norm_weight: torch.Tensor | None = None,
                 post_norm_eps: float = 1e-12,
                 split_down=None):
        g = workspace.geometry
        rows = source.shape[0]
        _validate_inputs(source, ids, probabilities, padding, g, workspace.buffer.device, rows)
        if g.activation == "swiglu":
            if not math.isfinite(clamp) or clamp <= 0:
                raise ValueError("MegaMoE SwiGLU clamp must be finite and positive")
        else:
            if math.isnan(clamp) or clamp <= 0:
                raise ValueError("MegaMoE ReLU2 clamp must be positive or infinite")
        if (shared is not None) != bool(g.shared_experts):
            raise ValueError("MegaMoE shared weights must match the workspace geometry")
        if g.with_post_norm:
            expected_norm_rows = g.experts + (1 if g.shared_experts > 0 else 0)
            if (post_expert_norm_weight is None
                    or post_expert_norm_weight.shape != (expected_norm_rows, g.hidden)
                    or post_expert_norm_weight.dtype != torch.float32
                    or not post_expert_norm_weight.is_contiguous()
                    or post_expert_norm_weight.device != workspace.buffer.device):
                raise ValueError(
                    f"MegaMoE with_post_norm requires contiguous FP32 [{expected_norm_rows}, hidden] weights on workspace device"
                )
            if not math.isfinite(post_norm_eps) or post_norm_eps < 0:
                raise ValueError("MegaMoE post_norm_eps must be finite and nonnegative")
            record_numeric_tensor(post_expert_norm_weight)
        elif post_expert_norm_weight is not None:
            raise ValueError("post_expert_norm_weight requires MegaMoeGeometry(with_post_norm=True)")
        host_rows = 0 if host_tier is None else host_tier.rows
        indirection = bool(getattr(host_tier, "indirection", False))
        use_csf = bool(csf_scales is not None or csf_desc is not None or getattr(host_tier, "use_csf", False))
        hbm_slots = host_tier.hbm_slots if indirection else (g.experts - host_rows)
        if host_tier is not None and host_tier.geometry != g:
            raise ValueError("MegaMoE host tier must match the protocol workspace geometry")
        if type(compute_sm_count) is not int or compute_sm_count < 0:
            raise ValueError("MegaMoE compute_sm_count must be a nonnegative integer")
        _validate_weights(routed, g, shared=False, count=hbm_slots, csf=use_csf, l1_only=g.l1_only_sparse)
        if shared is not None:
            _validate_weights(shared, g, shared=True)
        self.matrices = list((*routed.gate_up, *routed.down))
        if shared is not None:
            self.matrices.extend((*shared.gate_up, *shared.down))
        self.host_tier = host_tier
        self.csf_scales = csf_scales
        self.csf_desc = csf_desc
        self.post_expert_norm_weight = post_expert_norm_weight
        self.split_down = split_down
        self.control = host_tier.control if host_tier is not None else csf_control
        self.descriptors = None if host_tier is None else host_tier.descriptors
        self.live_slot_map = host_tier.live_slot_map if indirection else None
        self.layer_epoch = host_tier.layer_epoch if indirection else None
        if host_tier is not None:
            _validate_weights(host_tier.weights, g, shared=False, count=host_rows, csf=use_csf, l1_only=g.l1_only_sparse)
            self.matrices.extend(host_tier.device_views)
        if g.l1_only_sparse:
            if split_down is None:
                raise ValueError("MegaMoE l1_only_sparse requires split_down weights")
            self.matrices.extend((
                split_down.w_hbm,
                split_down.w_host,
                split_down.down_slot_map,
                split_down.s_base,
                split_down.s_delta,
                split_down.post_norm_bf16,
            ))
        if any(t.device != workspace.buffer.device for t in
               (source, ids, probabilities, padding, *self.matrices)):
            raise ValueError("MegaMoE operands and workspace must share one CUDA device")
        for tensor in self.matrices:
            if tensor.numel() > 0:
                record_numeric_tensor(tensor)
        block_m = workspace.library.get_block_m_for_mega_moe(
            1, g.experts, g.capacity, rows, g.top_k, "fp8xfp4") if shared is not None else 1
        prefill_bm = (
            int(workspace.library.get_block_m_for_mega_moe(1, g.experts, g.capacity, rows, g.top_k, "fp8xfp4"))
            if g.l1_only_sparse else 16
        )
        if g.l1_only_sparse:
            if prefill_bm <= 0 or prefill_bm > 256:
                raise ValueError(
                    f"MegaMoE l1_only_sparse requires producer block_m in [1, 256], got {prefill_bm}"
                )
            if rows > 32 or prefill_bm > 16:
                max_pb = g.experts + triton.cdiv(rows * g.top_k, prefill_bm)
                if max_pb > workspace.sparse_meta.shape[0] or max_pb * prefill_bm > workspace.dense_act_val.shape[0]:
                    raise ValueError(
                        f"MegaMoE l1_only_sparse workspace cannot hold {max_pb} blocks x block_m={prefill_bm} "
                        f"(rows={rows}, experts={g.experts}, top_k={g.top_k})"
                    )
        q = MegaMoeQuery(rows, g.experts, g.capacity, g.top_k, g.hidden, g.intermediate,
            g.shared_experts, tuple(workspace.views[1].stride()),
            tuple(workspace.views[5].stride()) if shared is not None else (0, 0), block_m, clamp,
            host_rows, 0 if host_tier is None else host_tier.host_lane_clusters, host_shared_first,
            indirection=indirection, hbm_slots=hbm_slots if indirection else 0,
            compute_sm_count=compute_sm_count, activation=g.activation,
            with_post_norm=g.with_post_norm, post_norm_eps=float(post_norm_eps),
            tiled_weights=g.tiled_weights, l1_only_sparse=g.l1_only_sparse,
            prefill_block_m=prefill_bm)
        self.workspace = workspace
        self.plan = native_plan(contract=CONTRACT, query=q, device=source.device,
            scratch_bytes=lambda tactic: 0,
            compile_jobs=lambda tactic, device: (CompileJob.create(
                "hyperflare_recipes.components.megamoe:compile_inputs", CONTRACT.encode_query(q), device.ordinal),),
            materialize=lambda tactic: _State(q, workspace))
        if indirection:
            _DYNAMIC_TIERS[self.plan.handle] = host_tier

        examples = [source, ids, probabilities, padding]

        def prepare(state):
            source, ids, probabilities, padding = examples
            output = torch.empty_like(source)
            return PreparedCall(run=lambda: state.run(source, ids, probabilities, padding,
                self.matrices, output, workspace.buffer, self.control, self.descriptors,
                self.live_slot_map, self.layer_epoch,
                getattr(self.host_tier, "predictor_binding", None) if indirection else None,
                post_expert_norm_weight=self.post_expert_norm_weight),
                output=output, owners=(workspace, self.matrices, self.host_tier, self.csf_scales, self.csf_desc,
                                       self.post_expert_norm_weight, self.split_down))

        declare(session, (self.plan.request(name=name, prepare_call=prepare),))
        register_finalizer(session, examples.clear)

    def __call__(self, source, ids, probabilities, padding, *, staged=None):
        _validate_inputs(source, ids, probabilities, padding, self.workspace.geometry,
                         self.workspace.buffer.device, self.plan.query.rows)
        output = torch.empty_like(source)
        matrices, control = self.matrices, self.control
        base_control, staged_mask, staged_min_cold = None, None, 0
        staged_req_seq, staged_queue_header, staged_compact = None, None, 0
        if staged is not None:
            if self.plan.query.l1_only_sparse:
                raise ValueError("expert staging is not supported with l1_only_sparse")
            if self.host_tier is None:
                raise ValueError("expert staging requires a prepared host tier")
            stager, pending = staged
            if stager.tier is not self.host_tier:
                raise ValueError("expert staging must use the consumer's immutable host rows")
            planes, control = stager.finish(pending, source)
            matrices = [*self.matrices[:-4], *planes]
            if self.plan.query.indirection:
                base_control = self.control
                staged_mask = pending.staged_mask
                staged_min_cold = stager.query.min_cold
                staged_req_seq = pending.req_seq
                staged_queue_header = pending.worker_queue_header
                staged_compact = int(bool(getattr(pending, "compact", False)))
        _run(source, ids, probabilities, padding, matrices, output,
             self.workspace.buffer, control, self.descriptors,
             self.live_slot_map, self.layer_epoch, self.plan.handle,
             base_control, staged_mask, staged_min_cold, staged_req_seq, staged_queue_header, staged_compact,
             self.post_expert_norm_weight)
        if staged is not None:
            stager.observe(control)
        return output

    def encoded(self, source, inputs=None, *, staged=None, layer_entered=False):
        """Consume activations, scales and routes written into this workspace.

        The producer must write every active input row and shared-expert scale
        row in the layout returned by ``encoded_inputs``. It must mask inactive
        routes before this call. The workspace cannot serve another invocation
        until the fused expert kernel completes.
        """
        q = self.plan.query
        if (source.shape != (q.rows, q.hidden) or source.dtype != torch.bfloat16
                or source.device != self.workspace.buffer.device or not source.is_contiguous()):
            raise ValueError("encoded MegaMoE requires its prepared BF16 producer shape and device")
        output = torch.empty_like(source)
        if inputs is None:
            inputs = self.encoded_inputs()[:2]
        # The native view slicer creates separate Tensor storages over one CUDA
        # allocation. Explicit reads order producers even when the compiler
        # cannot infer that those storages alias the protocol buffer.
        routed = self.encoded_inputs()[2:4]
        matrices, control = self.matrices, self.control
        base_control, staged_mask, staged_min_cold = None, None, 0
        staged_req_seq, staged_queue_header, staged_compact = None, None, 0
        if staged is not None:
            if q.l1_only_sparse:
                raise ValueError("expert staging is not supported with l1_only_sparse")
            if self.host_tier is None:
                raise ValueError("expert staging requires a prepared host tier")
            stager, pending = staged
            if stager.tier is not self.host_tier:
                raise ValueError("expert staging must use the consumer's immutable host rows")
            planes, control = stager.finish(pending, source)
            matrices = [*self.matrices[:-4], *planes]
            if q.indirection:
                base_control = self.control
                staged_mask = pending.staged_mask
                staged_min_cold = stager.query.min_cold
                staged_req_seq = pending.req_seq
                staged_queue_header = pending.worker_queue_header
                staged_compact = int(bool(getattr(pending, "compact", False)))
        _run_encoded(source, [*inputs, *routed], matrices, output, self.workspace.buffer,
                     control, self.descriptors, self.live_slot_map, self.layer_epoch, self.plan.handle,
                     base_control, staged_mask, staged_min_cold, staged_req_seq, staged_queue_header,
                     staged_compact, layer_entered=bool(layer_entered),
                     post_expert_norm_weight=self.post_expert_norm_weight)
        if staged is not None:
            stager.observe(control)
        return output

    def encoded_inputs(self):
        """Return producer views and the selected shared-scale row grouping."""
        q = self.plan.query
        x, scales, ids, probabilities, _, shared_scales, *_ = self.workspace.views
        return (x[:q.rows], scales[:q.rows], ids[:q.rows], probabilities[:q.rows],
                shared_scales[:q.rows] if q.shared_experts else None, q.shared_block_m)
