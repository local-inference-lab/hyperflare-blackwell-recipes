# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity, aliasing, poison, and runtime-API tests for fused RoCE mHC post-Y RMSNorm."""

from __future__ import annotations

import os
import threading
import time
from types import SimpleNamespace

import pytest
import torch

from b12x.comm.roce._cute_intrinsics import CTRL16_ACTIVE_RAILS, ROCE_MAX_RAILS
from b12x.comm.roce.roce_oneshot import DEFAULT_BLOCKS
from ignition.components import roce
from ignition.components.roce._proxy import Layout

from hyperflare_recipes.components._roce_mhc_post_y_norm_cute import (
    _mhc_grid_blocks,
    get_launcher,
)
from hyperflare_recipes.components.mhc import MHCWeights
from hyperflare_recipes.components.mhc_overlap import (
    PreparedFusedMhcAllReducePostYNorm,
    roce_all_reduce_mhc_post_y_norm,
    roce_prepare_mhc_post_y_norm,
    roce_supports_mhc_post_y_norm,
    supports_fused_mhc_allreduce,
)


pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="explicit CUDA assignment required",
)


def _host_to_device_ptr(host_ptr: int) -> int:
    from cuda.bindings import runtime as cudart

    err, dev_ptr = cudart.cudaHostGetDevicePointer(host_ptr, 0)
    if err != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"cudaHostGetDevicePointer failed: {err}")
    return int(dev_ptr)


class _SimulatedRoceRegion:
    """Pinned host ABI-16 RoCE region + device counters for single-GPU kernel tests."""

    def __init__(
        self,
        *,
        world_size: int = 4,
        hca_count: int = 2,
        slot_bytes: int = 256 * 1024,
        max_blocks: int = DEFAULT_BLOCKS,
        device: torch.device | str = "cuda:0",
    ) -> None:
        self.world_size = int(world_size)
        self.hca_count = int(hca_count)
        self.slot_bytes = int(slot_bytes)
        self.max_blocks = int(max_blocks)
        self.device = torch.device(device)
        self.layout = Layout(self.world_size, self.slot_bytes, 0, 0)
        self.region = torch.zeros(
            self.layout.total_bytes, dtype=torch.uint8, pin_memory=True
        )
        host_ptr = self.region.data_ptr()
        dev_ptr = _host_to_device_ptr(host_ptr)
        self.recv_base = dev_ptr + self.layout.recv_off
        self.flag_base = dev_ptr + self.layout.flag_off
        self.send_base = dev_ptr + self.layout.send_off
        self.ctrl_base = dev_ptr + self.layout.ctrl_off

        self.counter_classes = self.max_blocks.bit_length()
        self.counters = torch.zeros(
            32 + 4 * 3 * self.counter_classes,
            dtype=torch.uint8,
            device=self.device,
        )
        self.counters_u64 = self.counters[:32].view(torch.uint64)
        self.epoch_address = self.counters.data_ptr()
        self.poison_address = self.epoch_address + 8
        self.ready_address = self.epoch_address + 16

        ctrl_off = self.layout.ctrl_off
        self.ctrl_u64 = self.region[ctrl_off : ctrl_off + 16].view(torch.uint64).numpy()
        self.ctrl_u32 = self.region[ctrl_off : ctrl_off + 64].view(torch.uint32).numpy()
        self.ctrl_u32[CTRL16_ACTIVE_RAILS // 4] = self.hca_count

    def counter_addresses(self, grid_blocks: int) -> tuple[int, int]:
        cls = int(grid_blocks).bit_length() - 1
        stage = self.epoch_address + 32 + 4 * cls
        tail = self.epoch_address + 32 + 4 * (self.counter_classes + cls)
        return stage, tail

    def send_slice(self, slot: int, nbytes: int) -> torch.Tensor:
        start = self.layout.send_off + slot * self.slot_bytes
        return self.region[start : start + nbytes]

    def write_peer_payload(self, peer: int, slot: int, payload_cpu: torch.Tensor) -> None:
        raw = payload_cpu.contiguous().view(torch.uint8).reshape(-1)
        start = (
            self.layout.recv_off
            + (peer * self.layout.slots + slot) * self.slot_bytes
        )
        self.region[start : start + raw.numel()].copy_(raw)

    def write_peer_flag(self, peer: int, slot: int, hca: int, seq: int) -> None:
        off = (
            self.layout.flag_off
            + ((peer * self.layout.slots + slot) * ROCE_MAX_RAILS + hca)
            * self.layout.flag_stride
        )
        self.region[off : off + 8].view(torch.uint64).numpy()[0] = seq


def _reference_reduce(
    rank_payloads: list[torch.Tensor],
    dtype: torch.dtype,
) -> torch.Tensor:
    acc = rank_payloads[0].to(torch.float32)
    for tensor in rank_payloads[1:]:
        acc = acc + tensor.to(torch.float32)
    return acc.to(dtype)


def _reference_effective(
    inp: torch.Tensor, addend: torch.Tensor | None
) -> torch.Tensor:
    if addend is None:
        return inp
    return (inp.to(torch.float32) + addend.to(torch.float32)).to(inp.dtype)


def _dequant_mxfp8(a_values_u8: torch.Tensor, a_scales_u8: torch.Tensor) -> torch.Tensor:
    vals = a_values_u8.view(torch.float8_e4m3fn).to(torch.float32)
    scales = torch.pow(2.0, a_scales_u8.to(torch.float32) - 127.0)
    return vals.view(*a_scales_u8.shape, 32) * scales.unsqueeze(-1)


def _unfused_mhc_post_y_norm_reference(
    x_reduced: torch.Tensor,
    residual: torch.Tensor,
    prev_post: torch.Tensor,
    prev_comb: torch.Tensor,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    norm_eps: float,
    emit_mxfp8: bool,
    cluster_size: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    from b12x.norm.mhc import compile_cluster_post_y_norm

    tokens, _, hidden = residual.shape
    device = residual.device
    out = torch.empty((tokens, 4, hidden), dtype=torch.bfloat16, device=device)
    y = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
    a_values = (
        torch.empty((tokens, hidden), dtype=torch.uint8, device=device)
        if emit_mxfp8
        else None
    )
    a_scales = (
        torch.empty((tokens, hidden // 32), dtype=torch.uint8, device=device)
        if emit_mxfp8
        else None
    )
    runner = compile_cluster_post_y_norm(
        int(device.index or 0),
        hidden,
        False,
        norm_eps,
        norm_weight.dtype,
        cluster_size=cluster_size,
        emit_mxfp8=emit_mxfp8,
    )
    runner(
        x_reduced,
        residual,
        prev_post,
        prev_comb,
        pre_mix,
        norm_weight,
        out,
        y,
        a_values=a_values,
        a_scales=a_scales,
        stream=torch.cuda.current_stream(device),
    )
    return out, y, a_values, a_scales


def _compile_matched_sinkhorn_reference(
    ordinal: int,
    hidden: int,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
):
    """Compile a non-signaling Sinkhorn reference with the concurrent-consumer CTA grid.

    For token counts up to 8, the fused read-only Sinkhorn kernel
    (``ReadOnlyFnFusedM18``) reduces ``hidden // 32`` K-tiles across its launch
    grid. When GPU completion-flag signaling (``has_done_flag=True``) is enabled
    on GPUs with 40 to 127 active SMs (such as 48-SM SM121), the SM-budget grid
    heuristic (``readonly_fn_fused_m18_grid_ctas`` with
    ``concurrent_consumer=True``) reserves 16 SMs instead of 8, which can
    select fewer CTAs and more K-tiles per CTA (for example, 32 instead of 40
    CTAs at ``hidden = 5120`` on 48-SM SM121). Passing that CTA count as
    ``m8_grid_ctas`` keeps the FP32 K-reduction tree identical between the
    non-signaling reference and the signaling kernel under test so bit-exact
    ``torch.equal`` assertions remain valid across all active SM counts.
    """
    from b12x.norm.mhc import (
        compile_readonly_fn_sinkhorn,
        readonly_fn_fused_m18_grid_ctas,
    )
    from b12x.preparation import get_active_sm_count

    active_sms = int(get_active_sm_count(ordinal))
    concurrent_m8_ctas = readonly_fn_fused_m18_grid_ctas(
        hidden, active_sms, concurrent_consumer=True
    )
    return compile_readonly_fn_sinkhorn(
        ordinal,
        hidden,
        rms_eps,
        hc_eps,
        sinkhorn_iters,
        m8_grid_ctas=concurrent_m8_ctas,
        has_done_flag=False,
    )


def _build_mock_roce_runtime(
    region: _SimulatedRoceRegion,
    *,
    rank: int,
    max_size: int = 256 * 1024,
    pipe_bytes: int = 0,
    pipe_threshold: int = 256 * 1024,
) -> roce.AllReduce:
    rt = object.__new__(roce.AllReduce)
    rt.ring = False
    rt.ring_open = False
    rt.ring_rs_ag = False
    rt.ring_rsag_allreduce = False
    rt._pipe_threshold_explicit = False
    rt.device = region.device
    rt.rank = int(rank)
    rt.world_size = region.world_size
    rt._closed = False
    rt._lock = threading.Lock()
    rt._proxy = SimpleNamespace(failed=lambda: False, error=lambda: "")
    rt._stream_event = torch.cuda.Event()
    rt._capture_event = torch.cuda.Event()
    rt._last_stream = None
    rt._capture_stream = None
    rt._capture_id = 0
    rt.max_size = int(max_size)
    rt.pipe_bytes = int(pipe_bytes)
    rt.pipe_threshold = int(pipe_threshold)
    rt._blocks = region.max_blocks
    rt._counter_classes = region.counter_classes
    rt.spin_limit = 20_000_000
    rt.rail_count = region.hca_count
    rt._layout = region.layout
    rt._slot_bytes = region.slot_bytes
    rt._region = region.region
    rt._counters = region.counters
    rt._counters_u64 = region.counters_u64
    rt._recv_base = region.recv_base
    rt._flag_base = region.flag_base
    rt._send_base = region.send_base
    rt._ctrl_base = region.ctrl_base
    rt._ctrl_u64_np = region.ctrl_u64
    rt._ctrl_u32_np = region.ctrl_u32
    rt._epoch_address = region.epoch_address
    rt._poison_address = region.poison_address
    rt._oneshot_ready_address = region.ready_address
    return rt


@pytest.mark.parametrize("hidden", [4096, 5120, 7168])
@pytest.mark.parametrize("norm_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("has_addend", [False, True])
@pytest.mark.parametrize("emit_mxfp8", [False, True])
def test_fused_mhc_post_y_norm_parity_against_unfused_b12x(
    hidden: int,
    norm_dtype: torch.dtype,
    has_addend: bool,
    emit_mxfp8: bool,
):
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    world_size = 4
    rank = 2
    hca_count = 2
    norm_eps = 1e-6

    # Cover single-block (tokens=1), multi-block exact (2, 4, 8), non-power-of-two
    # padded grids (3 -> 4, 5 -> 8, 7 -> 8), and multi-row-per-CTA (16) while
    # alternating ABI-16 slots 1 and 0.
    token_seq = (1, 2, 3, 4, 5, 7, 8, 16)
    max_nbytes = max(token_seq) * hidden * 2
    slot_bytes = ((max_nbytes + 4095) // 4096) * 4096

    region = _SimulatedRoceRegion(
        world_size=world_size,
        hca_count=hca_count,
        slot_bytes=slot_bytes,
        max_blocks=DEFAULT_BLOCKS,
        device=device,
    )
    launcher = get_launcher(
        world_size,
        rank,
        hidden,
        norm_eps,
        norm_dtype,
        region.layout.slots,
        region.layout.flag_stride,
        0,
        has_addend=has_addend,
        emit_mxfp8=emit_mxfp8,
        release_dependents=True,
        use_pdl=True,
    )

    gen = torch.Generator(device="cpu").manual_seed(2026 + hidden)
    norm_weight = (0.75 + 0.25 * torch.randn(hidden, generator=gen)).to(
        dtype=norm_dtype, device=device
    )

    for seq, tokens in enumerate(token_seq, start=1):
        slot = seq & 1
        nbytes = tokens * hidden * 2
        grid_blocks = _mhc_grid_blocks(tokens, DEFAULT_BLOCKS)
        stage_counter, tail_counter = region.counter_addresses(grid_blocks)

        raw_inputs = [
            torch.randn((tokens, hidden), generator=gen, dtype=torch.float32).to(
                torch.bfloat16
            )
            for _ in range(world_size)
        ]
        addend_cpu = (
            torch.randn((tokens, hidden), generator=gen, dtype=torch.float32).to(
                torch.bfloat16
            )
            if has_addend
            else None
        )
        effective = [
            _reference_effective(raw_inputs[r], addend_cpu if r == rank else None)
            for r in range(world_size)
        ]
        x_reduced_ref = _reference_reduce(effective, torch.bfloat16).to(device)

        residual = torch.randn((tokens, 4, hidden), generator=gen).to(
            dtype=torch.bfloat16, device=device
        )
        prev_post = (0.5 * torch.randn((tokens, 4), generator=gen)).to(
            dtype=torch.float32, device=device
        )
        prev_comb = (0.25 * torch.randn((tokens, 4, 4), generator=gen)).to(
            dtype=torch.float32, device=device
        )
        pre_mix = torch.softmax(torch.randn((tokens, 4), generator=gen), dim=-1).to(
            dtype=torch.float32, device=device
        )

        ref_out, ref_y, ref_av, ref_as = _unfused_mhc_post_y_norm_reference(
            x_reduced_ref,
            residual,
            prev_post,
            prev_comb,
            pre_mix,
            norm_weight,
            norm_eps=norm_eps,
            emit_mxfp8=emit_mxfp8,
            cluster_size=1,
        )
        # Also cross-check against 8-CTA DSM ClusterMhcPostYNorm on tokens=4.
        ref8_out = ref8_y = None
        if tokens == 4 and hidden == 5120:
            ref8_out, ref8_y, _, _ = _unfused_mhc_post_y_norm_reference(
                x_reduced_ref,
                residual,
                prev_post,
                prev_comb,
                pre_mix,
                norm_weight,
                norm_eps=norm_eps,
                emit_mxfp8=emit_mxfp8,
                cluster_size=8,
            )

        x_gpu = raw_inputs[rank].to(device)
        addend_gpu = addend_cpu.to(device) if addend_cpu is not None else None
        out_gpu = torch.empty((tokens, 4, hidden), dtype=torch.bfloat16, device=device)
        y_gpu = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
        a_values_gpu = (
            torch.empty((tokens, hidden), dtype=torch.uint8, device=device)
            if emit_mxfp8
            else None
        )
        a_scales_gpu = (
            torch.empty((tokens, hidden // 32), dtype=torch.uint8, device=device)
            if emit_mxfp8
            else None
        )

        responder_errors: list[Exception] = []

        def _host_proxy(
            expected_seq=seq,
            expected_slot=slot,
            expected_nbytes=nbytes,
            expected_staged=effective[rank].view(torch.uint8).reshape(-1),
            peers=effective,
        ) -> None:
            try:
                deadline = time.monotonic() + 10.0
                while int(region.ctrl_u64[0]) != expected_seq:
                    if time.monotonic() > deadline:
                        raise TimeoutError(
                            f"doorbell ctrl[0] did not reach {expected_seq}"
                        )
                    time.sleep(0.0001)
                assert int(region.ctrl_u32[4 + expected_slot]) == expected_nbytes
                assert int(region.ctrl_u32[6 + expected_slot]) == 0
                staged = region.send_slice(expected_slot, expected_nbytes).clone()
                assert torch.equal(staged, expected_staged)
                for peer in range(world_size):
                    if peer == rank:
                        continue
                    region.write_peer_payload(peer, expected_slot, peers[peer])
                time.sleep(0.00015)
                for peer in range(world_size):
                    if peer == rank:
                        continue
                    for hca in range(hca_count):
                        region.write_peer_flag(peer, expected_slot, hca, expected_seq)
            except Exception as exc:  # noqa: BLE001
                responder_errors.append(exc)

        thread = threading.Thread(target=_host_proxy, daemon=True)
        thread.start()
        launcher(
            x_gpu.data_ptr(),
            residual.data_ptr(),
            prev_post.data_ptr(),
            prev_comb.data_ptr(),
            pre_mix.data_ptr(),
            norm_weight.data_ptr(),
            out_gpu.data_ptr(),
            y_gpu.data_ptr(),
            tokens,
            nbytes,
            region.recv_base,
            region.flag_base,
            region.send_base,
            region.ctrl_base,
            region.slot_bytes,
            region.epoch_address,
            stage_counter,
            tail_counter,
            region.ready_address,
            region.poison_address,
            20_000_000,
            grid_blocks,
            addend_address=0 if addend_gpu is None else addend_gpu.data_ptr(),
            a_values_address=0 if a_values_gpu is None else a_values_gpu.data_ptr(),
            a_scales_address=0 if a_scales_gpu is None else a_scales_gpu.data_ptr(),
        )
        torch.cuda.synchronize(device)
        thread.join(timeout=10.0)
        assert not thread.is_alive()
        assert not responder_errors, f"host responder failed: {responder_errors!r}"

        assert int(region.counters_u64[0].item()) == seq
        assert int(region.counters_u64[1].item()) == 0
        if grid_blocks > 1:
            assert int(region.counters_u64[2].item()) == seq

        # Residual stream update out is bit-exact with unfused ClusterMhcPostYNorm.
        assert torch.equal(out_gpu.view(torch.uint16), ref_out.view(torch.uint16))
        # Normalized y matches single-CTA ClusterMhcPostYNorm bit-for-bit or within 1 BF16 ULP
        # (only the FP32 reduction tree order across 320 vs 640 threads can differ at 1e-7).
        y_ulp = (
            y_gpu.view(torch.uint16).to(torch.int32)
            - ref_y.view(torch.uint16).to(torch.int32)
        ).abs()
        assert int(y_ulp.max().item()) <= 1
        torch.testing.assert_close(y_gpu, ref_y, rtol=1e-2, atol=1e-2)
        if hidden == 4096:
            # At hidden=4096 both kernels use 512 threads (1 pack/thread): exact bit identity.
            assert torch.equal(y_gpu.view(torch.uint16), ref_y.view(torch.uint16))

        if emit_mxfp8:
            from b12x.quantization.mxfp8 import quantize_mxfp8_rows_torch

            assert a_values_gpu is not None and ref_av is not None
            assert a_scales_gpu is not None and ref_as is not None
            # Exact bit-for-bit match with reference MXFP8 quantization of y_gpu.
            direct_q = quantize_mxfp8_rows_torch(y_gpu)
            assert direct_q.scale_rows is not None
            assert torch.equal(
                a_scales_gpu, direct_q.scale_rows.view(tokens, hidden // 32).view(torch.uint8)
            )
            assert torch.equal(a_values_gpu, direct_q.values.view(torch.uint8))

            # Against unfused ClusterMhcPostYNorm: every 32-element group whose y
            # is bit-identical must produce bit-identical scales and FP8 values;
            # groups with a 1-BF16-ULP reduction-order tie can step the block
            # UE8M0 scale by 1 at power-of-two boundaries, so compare dequantized
            # values on differing groups.
            y_same_group = (
                (y_gpu.view(torch.uint16) == ref_y.view(torch.uint16))
                .view(tokens, hidden // 32, 32)
                .all(dim=-1)
            )
            assert torch.equal(a_scales_gpu[y_same_group], ref_as[y_same_group])
            assert torch.equal(
                a_values_gpu.view(tokens, hidden // 32, 32)[y_same_group],
                ref_av.view(tokens, hidden // 32, 32)[y_same_group],
            )
            if hidden == 4096:
                assert torch.equal(a_scales_gpu, ref_as)
                assert torch.equal(a_values_gpu, ref_av)
            elif not bool(y_same_group.all()):
                diff_mask = ~y_same_group
                dq_gpu = _dequant_mxfp8(a_values_gpu, a_scales_gpu)[diff_mask]
                dq_ref = _dequant_mxfp8(ref_av, ref_as)[diff_mask]
                torch.testing.assert_close(dq_gpu, dq_ref, rtol=1e-1, atol=5e-2)

        if ref8_out is not None and ref8_y is not None:
            assert torch.equal(out_gpu.view(torch.uint16), ref8_out.view(torch.uint16))
            y8_ulp = (
                y_gpu.view(torch.uint16).to(torch.int32)
                - ref8_y.view(torch.uint16).to(torch.int32)
            ).abs()
            assert int(y8_ulp.max().item()) <= 1


@pytest.mark.parametrize("norm_dtype", [torch.bfloat16, torch.float32])
def test_fused_mhc_unaligned_norm_weight_and_aliasing_safety(norm_dtype: torch.dtype):
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    world_size = 4
    rank = 1
    hca_count = 2
    tokens = 4
    hidden = 5120
    norm_eps = 1e-6
    nbytes = tokens * hidden * 2
    grid_blocks = _mhc_grid_blocks(tokens, DEFAULT_BLOCKS)

    region = _SimulatedRoceRegion(
        world_size=world_size, hca_count=hca_count, device=device
    )
    launcher = get_launcher(
        world_size,
        rank,
        hidden,
        norm_eps,
        norm_dtype,
        region.layout.slots,
        region.layout.flag_stride,
        0,
        has_addend=True,
        emit_mxfp8=True,
        release_dependents=False,
        use_pdl=True,
    )
    gen = torch.Generator(device="cpu").manual_seed(9090)
    raw_inputs = [
        torch.randn((tokens, hidden), generator=gen).to(torch.bfloat16)
        for _ in range(world_size)
    ]
    addend_cpu = torch.randn((tokens, hidden), generator=gen).to(torch.bfloat16)
    effective = [
        _reference_effective(raw_inputs[r], addend_cpu if r == rank else None)
        for r in range(world_size)
    ]
    x_reduced_ref = _reference_reduce(effective, torch.bfloat16).to(device)

    # Deliberately 4-byte aligned (not 16-byte aligned) norm_weight slice.
    elem_shift = 2 if norm_dtype == torch.bfloat16 else 1
    norm_backing = (0.75 + 0.25 * torch.randn(hidden + 8, generator=gen)).to(
        dtype=norm_dtype, device=device
    )
    norm_weight = norm_backing[elem_shift : elem_shift + hidden]
    assert norm_weight.data_ptr() % 4 == 0 and norm_weight.data_ptr() % 16 != 0

    residual_orig = torch.randn((tokens, 4, hidden), generator=gen).to(
        dtype=torch.bfloat16, device=device
    )
    prev_post = (0.5 * torch.randn((tokens, 4), generator=gen)).to(
        dtype=torch.float32, device=device
    )
    prev_comb = (0.25 * torch.randn((tokens, 4, 4), generator=gen)).to(
        dtype=torch.float32, device=device
    )
    pre_mix = torch.softmax(torch.randn((tokens, 4), generator=gen), dim=-1).to(
        dtype=torch.float32, device=device
    )

    ref_out, ref_y, _, _ = _unfused_mhc_post_y_norm_reference(
        x_reduced_ref,
        residual_orig,
        prev_post,
        prev_comb,
        pre_mix,
        norm_weight,
        norm_eps=norm_eps,
        emit_mxfp8=True,
        cluster_size=1,
    )

    for peer in range(world_size):
        if peer == rank:
            continue
        region.write_peer_payload(peer, 1, effective[peer])
        for hca in range(hca_count):
            region.write_peer_flag(peer, 1, hca, 1)

    # Alias out with residual AND alias y with x!
    x_gpu = raw_inputs[rank].to(device)
    addend_gpu = addend_cpu.to(device)
    residual_inplace = residual_orig.clone()
    a_values_gpu = torch.empty((tokens, hidden), dtype=torch.uint8, device=device)
    a_scales_gpu = torch.empty((tokens, hidden // 32), dtype=torch.uint8, device=device)
    stage_counter, tail_counter = region.counter_addresses(grid_blocks)

    launcher(
        x_gpu.data_ptr(),
        residual_inplace.data_ptr(),
        prev_post.data_ptr(),
        prev_comb.data_ptr(),
        pre_mix.data_ptr(),
        norm_weight.data_ptr(),
        residual_inplace.data_ptr(),  # out aliases residual
        x_gpu.data_ptr(),  # y aliases x
        tokens,
        nbytes,
        region.recv_base,
        region.flag_base,
        region.send_base,
        region.ctrl_base,
        region.slot_bytes,
        region.epoch_address,
        stage_counter,
        tail_counter,
        region.ready_address,
        region.poison_address,
        100_000,
        grid_blocks,
        addend_address=addend_gpu.data_ptr(),
        a_values_address=a_values_gpu.data_ptr(),
        a_scales_address=a_scales_gpu.data_ptr(),
    )
    torch.cuda.synchronize(device)
    assert torch.equal(residual_inplace.view(torch.uint16), ref_out.view(torch.uint16))
    y_ulp = (
        x_gpu.view(torch.uint16).to(torch.int32)
        - ref_y.view(torch.uint16).to(torch.int32)
    ).abs()
    assert int(y_ulp.max().item()) <= 1

    # Also verify y aliasing input_addend on slot 0 (seq=2).
    for peer in range(world_size):
        if peer == rank:
            continue
        region.write_peer_payload(peer, 0, effective[peer])
        for hca in range(hca_count):
            region.write_peer_flag(peer, 0, hca, 2)
    x2_gpu = raw_inputs[rank].to(device)
    addend2_gpu = addend_cpu.to(device)
    residual2_inplace = residual_orig.clone()
    launcher(
        x2_gpu.data_ptr(),
        residual2_inplace.data_ptr(),
        prev_post.data_ptr(),
        prev_comb.data_ptr(),
        pre_mix.data_ptr(),
        norm_weight.data_ptr(),
        residual2_inplace.data_ptr(),  # out aliases residual
        addend2_gpu.data_ptr(),  # y aliases input_addend
        tokens,
        nbytes,
        region.recv_base,
        region.flag_base,
        region.send_base,
        region.ctrl_base,
        region.slot_bytes,
        region.epoch_address,
        stage_counter,
        tail_counter,
        region.ready_address,
        region.poison_address,
        100_000,
        grid_blocks,
        addend_address=addend2_gpu.data_ptr(),
        a_values_address=a_values_gpu.data_ptr(),
        a_scales_address=a_scales_gpu.data_ptr(),
    )
    torch.cuda.synchronize(device)
    assert torch.equal(residual2_inplace.view(torch.uint16), ref_out.view(torch.uint16))
    y2_ulp = (
        addend2_gpu.view(torch.uint16).to(torch.int32)
        - ref_y.view(torch.uint16).to(torch.int32)
    ).abs()
    assert int(y2_ulp.max().item()) <= 1


def test_fused_mhc_cross_rank_bit_identical():
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    world_size = 4
    hca_count = 2
    tokens = 4
    hidden = 5120
    norm_eps = 1e-6
    nbytes = tokens * hidden * 2
    grid_blocks = _mhc_grid_blocks(tokens, DEFAULT_BLOCKS)

    gen = torch.Generator(device="cpu").manual_seed(4242)
    raw_inputs = [
        torch.randn((tokens, hidden), generator=gen).to(torch.bfloat16)
        for _ in range(world_size)
    ]
    addends = [
        torch.randn((tokens, hidden), generator=gen).to(torch.bfloat16)
        for _ in range(world_size)
    ]
    effective = [_reference_effective(raw_inputs[r], addends[r]) for r in range(world_size)]
    residual = torch.randn((tokens, 4, hidden), generator=gen).to(
        dtype=torch.bfloat16, device=device
    )
    prev_post = (0.5 * torch.randn((tokens, 4), generator=gen)).to(
        dtype=torch.float32, device=device
    )
    prev_comb = (0.25 * torch.randn((tokens, 4, 4), generator=gen)).to(
        dtype=torch.float32, device=device
    )
    pre_mix = torch.softmax(torch.randn((tokens, 4), generator=gen), dim=-1).to(
        dtype=torch.float32, device=device
    )
    norm_weight = (0.75 + 0.25 * torch.randn(hidden, generator=gen)).to(
        dtype=torch.bfloat16, device=device
    )

    outputs = []
    for rank in range(world_size):
        region = _SimulatedRoceRegion(
            world_size=world_size, hca_count=hca_count, device=device
        )
        launcher = get_launcher(
            world_size,
            rank,
            hidden,
            norm_eps,
            torch.bfloat16,
            region.layout.slots,
            region.layout.flag_stride,
            0,
            has_addend=True,
            emit_mxfp8=True,
            release_dependents=True,
            use_pdl=True,
        )
        for peer in range(world_size):
            if peer == rank:
                continue
            region.write_peer_payload(peer, 1, effective[peer])
            for hca in range(hca_count):
                region.write_peer_flag(peer, 1, hca, 1)
        x_gpu = raw_inputs[rank].to(device)
        add_gpu = addends[rank].to(device)
        out_gpu = torch.empty((tokens, 4, hidden), dtype=torch.bfloat16, device=device)
        y_gpu = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
        av_gpu = torch.empty((tokens, hidden), dtype=torch.uint8, device=device)
        as_gpu = torch.empty((tokens, hidden // 32), dtype=torch.uint8, device=device)
        stage_counter, tail_counter = region.counter_addresses(grid_blocks)
        launcher(
            x_gpu.data_ptr(),
            residual.data_ptr(),
            prev_post.data_ptr(),
            prev_comb.data_ptr(),
            pre_mix.data_ptr(),
            norm_weight.data_ptr(),
            out_gpu.data_ptr(),
            y_gpu.data_ptr(),
            tokens,
            nbytes,
            region.recv_base,
            region.flag_base,
            region.send_base,
            region.ctrl_base,
            region.slot_bytes,
            region.epoch_address,
            stage_counter,
            tail_counter,
            region.ready_address,
            region.poison_address,
            100_000,
            grid_blocks,
            addend_address=add_gpu.data_ptr(),
            a_values_address=av_gpu.data_ptr(),
            a_scales_address=as_gpu.data_ptr(),
        )
        torch.cuda.synchronize(device)
        outputs.append(
            (
                out_gpu.cpu().view(torch.uint16),
                y_gpu.cpu().view(torch.uint16),
                av_gpu.cpu(),
                as_gpu.cpu(),
            )
        )

    for other in outputs[1:]:
        for a, b in zip(outputs[0], other, strict=True):
            assert torch.equal(a, b)


@pytest.mark.parametrize("tokens,expected_grid", [(1, 1), (4, 4), (5, 8)])
@pytest.mark.parametrize("mode", ["nic_no_wait", "nic_with_wait", "sinkhorn_timeout"])
def test_fused_mhc_timeout_and_poison_propagation(
    tokens: int, expected_grid: int, mode: str
):
    from hyperflare_recipes.components._roce_mhc_post_y_norm_cute import (
        ERROR_KIND_SINKHORN_TIMEOUT,
    )

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    world_size = 4
    rank = 0
    hca_count = 2
    hidden = 5120
    missing_peer = 3
    missing_hca = 1
    nbytes = tokens * hidden * 2
    grid_blocks = _mhc_grid_blocks(tokens, DEFAULT_BLOCKS)
    assert grid_blocks == expected_grid
    wait_sinkhorn = mode != "nic_no_wait"

    region = _SimulatedRoceRegion(
        world_size=world_size, hca_count=hca_count, device=device
    )
    launcher = get_launcher(
        world_size,
        rank,
        hidden,
        1e-6,
        torch.bfloat16,
        region.layout.slots,
        region.layout.flag_stride,
        0,
        has_addend=False,
        emit_mxfp8=True,
        release_dependents=True,
        use_pdl=True,
        wait_sinkhorn_flag=wait_sinkhorn,
    )
    stage_counter, tail_counter = region.counter_addresses(grid_blocks)

    for peer in range(world_size):
        if peer == rank:
            continue
        for hca in range(hca_count):
            if mode != "sinkhorn_timeout" and peer == missing_peer and hca == missing_hca:
                continue
            region.write_peer_flag(peer, 1, hca, 1)

    x_gpu = torch.ones((tokens, hidden), dtype=torch.bfloat16, device=device)
    residual = torch.ones((tokens, 4, hidden), dtype=torch.bfloat16, device=device)
    prev_post = torch.ones((tokens, 4), dtype=torch.float32, device=device)
    prev_comb = torch.ones((tokens, 4, 4), dtype=torch.float32, device=device)
    pre_mix = torch.full((tokens, 4), 0.25, dtype=torch.float32, device=device)
    norm_weight = torch.ones((hidden,), dtype=torch.bfloat16, device=device)
    out_gpu = torch.full((tokens, 4, hidden), 5.0, dtype=torch.bfloat16, device=device)
    y_gpu = torch.full((tokens, hidden), 3.0, dtype=torch.bfloat16, device=device)
    av_gpu = torch.full((tokens, hidden), 0x5A, dtype=torch.uint8, device=device)
    as_gpu = torch.full((tokens, hidden // 32), 0x7B, dtype=torch.uint8, device=device)
    sentinels = (out_gpu.clone(), y_gpu.clone(), av_gpu.clone(), as_gpu.clone())
    sinkhorn_done_flag = torch.zeros((1,), dtype=torch.int32, device=device)
    flag_kw = (
        {"sinkhorn_done_flag_address": sinkhorn_done_flag.data_ptr()}
        if wait_sinkhorn
        else {}
    )

    t_first = time.monotonic()
    launcher(
        x_gpu.data_ptr(),
        residual.data_ptr(),
        prev_post.data_ptr(),
        prev_comb.data_ptr(),
        pre_mix.data_ptr(),
        norm_weight.data_ptr(),
        out_gpu.data_ptr(),
        y_gpu.data_ptr(),
        tokens,
        nbytes,
        region.recv_base,
        region.flag_base,
        region.send_base,
        region.ctrl_base,
        region.slot_bytes,
        region.epoch_address,
        stage_counter,
        tail_counter,
        region.ready_address,
        region.poison_address,
        64,
        grid_blocks,
        a_values_address=av_gpu.data_ptr(),
        a_scales_address=as_gpu.data_ptr(),
        **flag_kw,
    )
    torch.cuda.synchronize(device)
    assert time.monotonic() - t_first < 2.0

    assert int(region.ctrl_u64[1]) == 1
    if mode == "sinkhorn_timeout":
        assert int(region.ctrl_u32[12]) == rank
        assert int(region.ctrl_u32[13]) == 0xFFFFFFFF
        assert int(region.ctrl_u32[14]) == ERROR_KIND_SINKHORN_TIMEOUT
    else:
        assert int(region.ctrl_u32[12]) == missing_peer
        assert int(region.ctrl_u32[13]) == missing_hca
        assert int(region.ctrl_u32[14]) == 0
    assert int(region.counters_u64[0].item()) == 0
    assert int(region.counters_u64[1].item()) == 1
    if grid_blocks > 1:
        assert int(region.counters_u64[2].item()) == 1
    assert int(sinkhorn_done_flag.item()) == 0
    for actual, expected in zip((out_gpu, y_gpu, av_gpu, as_gpu), sentinels, strict=True):
        assert torch.equal(actual, expected)

    # Subsequent launch on a poisoned runtime exits immediately without touching outputs or ctrl[0].
    region.ctrl_u64[0] = 0
    t0 = time.monotonic()
    launcher(
        x_gpu.data_ptr(),
        residual.data_ptr(),
        prev_post.data_ptr(),
        prev_comb.data_ptr(),
        pre_mix.data_ptr(),
        norm_weight.data_ptr(),
        out_gpu.data_ptr(),
        y_gpu.data_ptr(),
        tokens,
        nbytes,
        region.recv_base,
        region.flag_base,
        region.send_base,
        region.ctrl_base,
        region.slot_bytes,
        region.epoch_address,
        stage_counter,
        tail_counter,
        region.ready_address,
        region.poison_address,
        20_000_000,
        grid_blocks,
        a_values_address=av_gpu.data_ptr(),
        a_scales_address=as_gpu.data_ptr(),
        **flag_kw,
    )
    torch.cuda.synchronize(device)
    assert time.monotonic() - t0 < 1.0
    assert int(region.ctrl_u64[0]) == 0
    assert int(region.counters_u64[0].item()) == 0
    for actual, expected in zip((out_gpu, y_gpu, av_gpu, as_gpu), sentinels, strict=True):
        assert torch.equal(actual, expected)


def test_roce_runtime_fused_mhc_api_end_to_end_and_validation():
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    world_size = 4
    rank = 0
    hca_count = 2
    tokens = 4
    hidden = 5120
    norm_eps = 1e-6

    region = _SimulatedRoceRegion(
        world_size=world_size, hca_count=hca_count, device=device
    )
    runtime = _build_mock_roce_runtime(
        region,
        rank=rank,
        max_size=256 * 1024,
        pipe_bytes=512 * 1024,
        pipe_threshold=256 * 1024,
    )

    assert roce_supports_mhc_post_y_norm(runtime, tokens, hidden, torch.bfloat16)
    assert roce_supports_mhc_post_y_norm(runtime, tokens, hidden, torch.float32)
    assert not roce_supports_mhc_post_y_norm(runtime, 0, hidden, torch.bfloat16)
    assert not roce_supports_mhc_post_y_norm(runtime, tokens, hidden + 16, torch.bfloat16)
    assert not roce_supports_mhc_post_y_norm(runtime, tokens, hidden, torch.float16)
    # 32 tokens * 5120 * 2 = 320 KiB > pipe_threshold (256 KiB) -> declined.
    assert not roce_supports_mhc_post_y_norm(runtime, 32, hidden, torch.bfloat16)

    prepared_runner = roce_prepare_mhc_post_y_norm(
        runtime,
        hidden,
        norm_eps,
        torch.bfloat16,
        has_addend=True,
        emit_mxfp8=True,
        release_dependents=True,
    )
    assert hasattr(prepared_runner, "__b12x_programs__")

    gen = torch.Generator(device="cpu").manual_seed(31415)
    raw_inputs = [
        torch.randn((tokens, hidden), generator=gen).to(torch.bfloat16)
        for _ in range(world_size)
    ]
    addend_cpu = torch.randn((tokens, hidden), generator=gen).to(torch.bfloat16)
    effective = [
        _reference_effective(raw_inputs[r], addend_cpu if r == rank else None)
        for r in range(world_size)
    ]
    x_reduced_ref = _reference_reduce(effective, torch.bfloat16).to(device)
    for peer in range(1, world_size):
        region.write_peer_payload(peer, 1, effective[peer])
        for hca in range(hca_count):
            region.write_peer_flag(peer, 1, hca, 1)

    x_gpu = raw_inputs[rank].to(device)
    add_gpu = addend_cpu.to(device)
    residual = torch.randn((tokens, 4, hidden), generator=gen).to(
        dtype=torch.bfloat16, device=device
    )
    prev_post = (0.5 * torch.randn((tokens, 4), generator=gen)).to(
        dtype=torch.float32, device=device
    )
    prev_comb = (0.25 * torch.randn((tokens, 4, 4), generator=gen)).to(
        dtype=torch.float32, device=device
    )
    pre_mix = torch.softmax(torch.randn((tokens, 4), generator=gen), dim=-1).to(
        dtype=torch.float32, device=device
    )
    norm_weight = (0.75 + 0.25 * torch.randn(hidden, generator=gen)).to(
        dtype=torch.bfloat16, device=device
    )

    ref_out, ref_y, _, ref_as = _unfused_mhc_post_y_norm_reference(
        x_reduced_ref,
        residual,
        prev_post,
        prev_comb,
        pre_mix,
        norm_weight,
        norm_eps=norm_eps,
        emit_mxfp8=True,
        cluster_size=1,
    )

    out, y, a_values, a_scales = roce_all_reduce_mhc_post_y_norm(
        runtime,
        x_gpu,
        residual,
        prev_post,
        prev_comb,
        pre_mix,
        norm_weight,
        norm_eps=norm_eps,
        input_addend=add_gpu,
        emit_mxfp8=True,
        release_dependents=True,
        launcher=prepared_runner,
    )
    torch.cuda.synchronize(device)
    assert int(region.counters_u64[0].item()) == 1
    assert torch.equal(out.view(torch.uint16), ref_out.view(torch.uint16))
    y_ulp = (
        y.view(torch.uint16).to(torch.int32) - ref_y.view(torch.uint16).to(torch.int32)
    ).abs()
    assert int(y_ulp.max().item()) <= 1
    assert a_values is not None and a_scales is not None and ref_as is not None
    assert torch.equal(a_scales, ref_as)

    # Omitted outputs passed with a dedicated capture stream allocate inside the
    # target device/stream context (graph capture succeeds and replays cleanly).
    capture_stream = torch.cuda.Stream(device=device)
    capture_stream.wait_stream(torch.cuda.current_stream(device))
    cap_graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(cap_graph, stream=capture_stream):
            cap_out, cap_y, cap_av, cap_as = roce_all_reduce_mhc_post_y_norm(
                runtime,
                x_gpu,
                residual,
                prev_post,
                prev_comb,
                pre_mix,
                norm_weight,
                norm_eps=norm_eps,
                input_addend=add_gpu,
                emit_mxfp8=True,
                release_dependents=True,
                stream=capture_stream,
                launcher=prepared_runner,
            )
        torch.cuda.synchronize(device)
        for peer in range(1, world_size):
            region.write_peer_payload(peer, 0, effective[peer])
            for hca in range(hca_count):
                region.write_peer_flag(peer, 0, hca, 2)
        cap_out.fill_(float("nan"))
        cap_y.fill_(float("nan"))
        cap_graph.replay()
        torch.cuda.synchronize(device)
        assert int(region.counters_u64[0].item()) == 2
        assert torch.equal(cap_out.view(torch.uint16), ref_out.view(torch.uint16))
        assert cap_av is not None and cap_as is not None
        assert torch.equal(cap_as, ref_as)
    finally:
        cap_graph.reset()

    # Validation checks reject mismatched operands before touching epoch counters.
    with pytest.raises(ValueError, match="emit_mxfp8=False"):
        roce_all_reduce_mhc_post_y_norm(
            runtime,
            x_gpu,
            residual,
            prev_post,
            prev_comb,
            pre_mix,
            norm_weight,
            norm_eps=norm_eps,
            a_values=a_values,
            emit_mxfp8=False,
        )
    with pytest.raises(ValueError, match="does not match"):
        roce_all_reduce_mhc_post_y_norm(
            runtime,
            x_gpu,
            residual,
            prev_post,
            prev_comb,
            pre_mix,
            norm_weight,
            norm_eps=norm_eps,
            input_addend=None,  # launcher was prepared with has_addend=True
            emit_mxfp8=True,
            release_dependents=True,
            launcher=prepared_runner,
        )
    with pytest.raises(ValueError, match="does not match"):
        roce_all_reduce_mhc_post_y_norm(
            runtime,
            x_gpu,
            residual,
            prev_post,
            prev_comb,
            pre_mix,
            norm_weight,
            norm_eps=norm_eps,
            input_addend=add_gpu,
            emit_mxfp8=False,  # launcher was prepared with emit_mxfp8=True
            release_dependents=True,
            launcher=prepared_runner,
        )
    with pytest.raises(ValueError, match="norm_eps"):
        roce_all_reduce_mhc_post_y_norm(
            runtime,
            x_gpu,
            residual,
            prev_post,
            prev_comb,
            pre_mix,
            norm_weight,
            norm_eps=-1e-6,
            input_addend=add_gpu,
            emit_mxfp8=True,
        )
    assert int(region.counters_u64[0].item()) == 2


def test_fused_mhc_partial_pass_tail_and_zero_row_mxfp8():
    """Verify non-multiple-of-pass_packs hidden tail (4224) and neutral UE8M0 scale on zero rows."""
    from b12x.quantization.mxfp8 import quantize_mxfp8_rows_torch

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    world_size = 4
    rank = 0
    hca_count = 2
    tokens = 3  # grid=4 with one inactive CTA (bidx=3)
    hidden = 4224  # packs=528, pass_packs=288 -> pass 1 has 48 inactive tail lanes
    norm_eps = 1e-6
    nbytes = tokens * hidden * 2
    grid_blocks = _mhc_grid_blocks(tokens, DEFAULT_BLOCKS)
    assert grid_blocks == 4

    region = _SimulatedRoceRegion(
        world_size=world_size, hca_count=hca_count, slot_bytes=64 * 1024, device=device
    )
    launcher = get_launcher(
        world_size,
        rank,
        hidden,
        norm_eps,
        torch.bfloat16,
        region.layout.slots,
        region.layout.flag_stride,
        0,
        has_addend=False,
        emit_mxfp8=True,
        release_dependents=False,
        use_pdl=True,
    )

    gen = torch.Generator(device="cpu").manual_seed(6060)
    raw_inputs = [
        torch.randn((tokens, hidden), generator=gen).to(torch.bfloat16)
        for _ in range(world_size)
    ]
    # Make row 1 identically zero across all ranks to verify neutral scale byte 127.
    for tensor in raw_inputs:
        tensor[1].zero_()
    x_reduced = _reference_reduce(raw_inputs, torch.bfloat16).to(device)
    residual = torch.randn((tokens, 4, hidden), generator=gen).to(
        dtype=torch.bfloat16, device=device
    )
    residual[1].zero_()
    prev_post = (0.5 * torch.randn((tokens, 4), generator=gen)).to(
        dtype=torch.float32, device=device
    )
    prev_comb = (0.25 * torch.randn((tokens, 4, 4), generator=gen)).to(
        dtype=torch.float32, device=device
    )
    pre_mix = torch.softmax(torch.randn((tokens, 4), generator=gen), dim=-1).to(
        dtype=torch.float32, device=device
    )
    norm_weight = (0.75 + 0.25 * torch.randn(hidden, generator=gen)).to(
        dtype=torch.bfloat16, device=device
    )

    for peer in range(1, world_size):
        region.write_peer_payload(peer, 1, raw_inputs[peer])
        for hca in range(hca_count):
            region.write_peer_flag(peer, 1, hca, 1)

    x_gpu = raw_inputs[rank].to(device)
    out_gpu = torch.empty((tokens, 4, hidden), dtype=torch.bfloat16, device=device)
    y_gpu = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
    av_gpu = torch.empty((tokens, hidden), dtype=torch.uint8, device=device)
    as_gpu = torch.empty((tokens, hidden // 32), dtype=torch.uint8, device=device)
    stage_counter, tail_counter = region.counter_addresses(grid_blocks)

    launcher(
        x_gpu.data_ptr(),
        residual.data_ptr(),
        prev_post.data_ptr(),
        prev_comb.data_ptr(),
        pre_mix.data_ptr(),
        norm_weight.data_ptr(),
        out_gpu.data_ptr(),
        y_gpu.data_ptr(),
        tokens,
        nbytes,
        region.recv_base,
        region.flag_base,
        region.send_base,
        region.ctrl_base,
        region.slot_bytes,
        region.epoch_address,
        stage_counter,
        tail_counter,
        region.ready_address,
        region.poison_address,
        100_000,
        grid_blocks,
        a_values_address=av_gpu.data_ptr(),
        a_scales_address=as_gpu.data_ptr(),
    )
    torch.cuda.synchronize(device)

    ref_out, ref_y, ref_av, ref_as = _unfused_mhc_post_y_norm_reference(
        x_reduced,
        residual,
        prev_post,
        prev_comb,
        pre_mix,
        norm_weight,
        norm_eps=norm_eps,
        emit_mxfp8=True,
        cluster_size=1,
    )
    assert torch.equal(out_gpu.view(torch.uint16), ref_out.view(torch.uint16))
    y_ulp = (
        y_gpu.view(torch.uint16).to(torch.int32) - ref_y.view(torch.uint16).to(torch.int32)
    ).abs()
    assert int(y_ulp.max().item()) <= 1

    # Zero row must produce zero BF16 y, zero-magnitude FP8 values (0x00 or -0.0 = 0x80),
    # and neutral UE8M0 scale 127; exact sign-bit parity is checked against direct_q below.
    assert torch.all(y_gpu[1] == 0)
    assert torch.all((av_gpu[1] & 0x7F) == 0)
    assert torch.all(as_gpu[1] == 127)

    direct_q = quantize_mxfp8_rows_torch(y_gpu)
    assert direct_q.scale_rows is not None
    assert torch.equal(
        as_gpu, direct_q.scale_rows.view(tokens, hidden // 32).view(torch.uint8)
    )
    assert torch.equal(av_gpu, direct_q.values.view(torch.uint8))
    assert ref_as is not None and ref_av is not None
    y_same_group = (
        (y_gpu.view(torch.uint16) == ref_y.view(torch.uint16))
        .view(tokens, hidden // 32, 32)
        .all(dim=-1)
    )
    assert torch.equal(as_gpu[y_same_group], ref_as[y_same_group])
    assert torch.equal(
        av_gpu.view(tokens, hidden // 32, 32)[y_same_group],
        ref_av.view(tokens, hidden // 32, 32)[y_same_group],
    )
    if not bool(y_same_group.all()):
        diff_mask = ~y_same_group
        dq_gpu = _dequant_mxfp8(av_gpu, as_gpu)[diff_mask]
        dq_ref = _dequant_mxfp8(ref_av, ref_as)[diff_mask]
        torch.testing.assert_close(dq_gpu, dq_ref, rtol=1e-1, atol=5e-2)


def test_fused_mhc_compile_planning_and_capture_guards():
    from b12x._lib.compile_plan import (
        DeferredCuTeKernel,
        evict_planning_artifacts,
        load_programs,
        plan_compilations,
        program_keys,
    )
    from b12x._lib.compile_pool import CompileJob, describe_compilation
    from b12x._lib.program_cache import evict_unretained
    from hyperflare_recipes.components._roce_mhc_post_y_norm_cute import (
        is_launcher_prepared,
    )

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    world_size = 2
    rank = 1
    hidden = 5120
    norm_eps = 1e-6
    hca_count = 1
    evict_unretained(frozenset())

    assert not is_launcher_prepared(
        world_size,
        rank,
        hidden,
        norm_eps,
        torch.bfloat16,
        2,
        128,
        0,
        has_addend=False,
        emit_mxfp8=False,
        release_dependents=False,
        use_pdl=True,
    )

    job = CompileJob.create(
        "hyperflare_recipes.components._roce_mhc_post_y_norm_cute:get_launcher",
        world_size,
        rank,
        hidden,
        norm_eps,
        "bfloat16",
        2,
        128,
        CompileJob.DEVICE_ORDINAL,
        has_addend=False,
        emit_mxfp8=False,
        release_dependents=False,
        use_pdl=True,
    )
    plan = describe_compilation(job)
    assert len(plan.programs) == 1
    assert plan.programs[0].dialect == "cute"
    assert plan.programs[0].name == "comm.roce.oneshot_mhc_post_y_norm"
    assert not is_launcher_prepared(
        world_size,
        rank,
        hidden,
        norm_eps,
        torch.bfloat16,
        2,
        128,
        0,
        has_addend=False,
        emit_mxfp8=False,
        release_dependents=False,
        use_pdl=True,
    )

    region = _SimulatedRoceRegion(
        world_size=world_size, hca_count=hca_count, device=device
    )
    runtime = _build_mock_roce_runtime(region, rank=rank)
    with plan_compilations():
        planned_runner = roce_prepare_mhc_post_y_norm(
            runtime,
            hidden,
            norm_eps,
            torch.bfloat16,
            has_addend=False,
            emit_mxfp8=False,
            release_dependents=False,
            use_pdl=True,
        )
    assert isinstance(planned_runner.__b12x_dependencies__[0], DeferredCuTeKernel)
    assert program_keys(planned_runner) == plan.programs
    assert not is_launcher_prepared(
        world_size,
        rank,
        hidden,
        norm_eps,
        torch.bfloat16,
        2,
        128,
        0,
        has_addend=False,
        emit_mxfp8=False,
        release_dependents=False,
        use_pdl=True,
    )

    # Inside CUDA graph capture, both an unprepared launcher=None call and an
    # unloaded deferred launcher must raise before launching or disk-loading.
    x = torch.zeros((1, hidden), dtype=torch.bfloat16, device=device)
    res = torch.zeros((1, 4, hidden), dtype=torch.bfloat16, device=device)
    pp = torch.zeros((1, 4), dtype=torch.float32, device=device)
    pc = torch.zeros((1, 4, 4), dtype=torch.float32, device=device)
    pm = torch.zeros((1, 4), dtype=torch.float32, device=device)
    nw = torch.ones((hidden,), dtype=torch.bfloat16, device=device)
    out = torch.empty_like(res)
    y = torch.empty_like(x)
    stream = torch.cuda.Stream(device=device)
    for supplied in (None, planned_runner):
        graph = torch.cuda.CUDAGraph()
        with pytest.raises(RuntimeError, match="CUDA graph capture"):
            with torch.cuda.graph(graph, stream=stream):
                roce_all_reduce_mhc_post_y_norm(
                    runtime,
                    x,
                    res,
                    pp,
                    pc,
                    pm,
                    nw,
                    out,
                    y,
                    norm_eps=norm_eps,
                    emit_mxfp8=False,
                    release_dependents=False,
                    use_pdl=True,
                    launcher=supplied,
                )

    evict_planning_artifacts(plan.programs)
    compiled_runner = roce_prepare_mhc_post_y_norm(
        runtime,
        hidden,
        norm_eps,
        torch.bfloat16,
        has_addend=False,
        emit_mxfp8=False,
        release_dependents=False,
        use_pdl=True,
    )
    assert is_launcher_prepared(
        world_size,
        rank,
        hidden,
        norm_eps,
        torch.bfloat16,
        2,
        128,
        0,
        has_addend=False,
        emit_mxfp8=False,
        release_dependents=False,
        use_pdl=True,
    )
    load_programs(compiled_runner)
    load_programs(planned_runner)
    assert planned_runner.__b12x_dependencies__[0]._resolved is not None

    # After eviction, is_launcher_prepared returns False again.
    evict_unretained(frozenset())
    assert not is_launcher_prepared(
        world_size,
        rank,
        hidden,
        norm_eps,
        torch.bfloat16,
        2,
        128,
        0,
        has_addend=False,
        emit_mxfp8=False,
        release_dependents=False,
        use_pdl=True,
    )


@pytest.mark.parametrize("has_addend", [False, True])
@pytest.mark.parametrize("emit_mxfp8", [False, True])
def test_prepared_fused_mhc_roce_eager_and_graph_replay(
    has_addend: bool,
    emit_mxfp8: bool,
):
    """Exercise PreparedFusedMhcAllReducePostYNorm over RoCE for eager and CUDA-graph replay."""
    if torch.cuda.get_device_capability(0)[0] < 12:
        pytest.skip("fused mHC all-reduce requires SM120 or newer")

    from b12x.preparation import PreparationSession
    from b12x.quantization.mxfp8 import quantize_mxfp8_rows_torch

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    world_size, rank, hca_count = 4, 2, 2
    tokens, hidden = 5, 5120
    norm_eps = 1e-6

    region = _SimulatedRoceRegion(
        world_size=world_size,
        hca_count=hca_count,
        slot_bytes=256 * 1024,
        device=device,
    )
    rt = _build_mock_roce_runtime(region, rank=rank, max_size=256 * 1024)
    assert supports_fused_mhc_allreduce(rt, tokens, hidden, torch.bfloat16, device=device)

    gen = torch.Generator(device="cpu").manual_seed(
        2026 + int(has_addend) * 13 + int(emit_mxfp8) * 29
    )
    weights = MHCWeights(
        fn=torch.zeros((24, 4 * hidden), dtype=torch.float32, device=device),
        scale=torch.zeros((3,), dtype=torch.float32, device=device),
        base=torch.zeros((24,), dtype=torch.float32, device=device),
        norm=(0.75 + 0.25 * torch.randn((hidden,), generator=gen)).to(
            dtype=torch.bfloat16, device=device
        ),
    )
    x = torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device)
    addend = (
        torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device)
        if has_addend
        else None
    )
    residual = (torch.randn((tokens, 4, hidden), generator=gen) * 0.5).to(
        dtype=torch.bfloat16, device=device
    )
    prev_post = torch.rand((tokens, 4), generator=gen, dtype=torch.float32).to(device)
    prev_comb = torch.softmax(
        torch.randn((tokens, 4, 4), generator=gen, dtype=torch.float32), dim=-1
    ).to(device)
    pre_mix = torch.softmax(
        torch.randn((tokens, 4), generator=gen, dtype=torch.float32), dim=-1
    ).to(device)

    def stage_peer_slot(seq: int):
        slot = seq & 1
        peer_xs = [
            (torch.randn((tokens, hidden), generator=gen) * 0.4).to(torch.bfloat16)
            for _ in range(world_size)
        ]
        add_cpu = (
            (torch.randn((tokens, hidden), generator=gen) * 0.2).to(torch.bfloat16)
            if has_addend
            else None
        )
        x.copy_(peer_xs[rank])
        if addend is not None:
            addend.copy_(add_cpu)
        effective = [
            _reference_effective(peer_xs[p], add_cpu if p == rank else None)
            for p in range(world_size)
        ]
        for peer in range(world_size):
            if peer == rank:
                continue
            region.write_peer_payload(peer, slot, effective[peer])
            for hca in range(hca_count):
                region.write_peer_flag(peer, slot, hca, seq)
        reduced = _reference_reduce(effective, torch.bfloat16).to(device)
        ref = _unfused_mhc_post_y_norm_reference(
            reduced,
            residual,
            prev_post,
            prev_comb,
            pre_mix,
            weights.norm,
            norm_eps=norm_eps,
            emit_mxfp8=emit_mxfp8,
            cluster_size=1,
        )
        torch.cuda.synchronize(device)
        return ref

    def assert_matches(outputs, ref):
        out_t, y_t, av_t, as_t = outputs
        ref_out, ref_y, ref_av, ref_as = ref
        assert torch.equal(out_t.view(torch.uint16), ref_out.view(torch.uint16))
        y_ulp = (
            y_t.view(torch.uint16).to(torch.int32)
            - ref_y.view(torch.uint16).to(torch.int32)
        ).abs()
        assert int(y_ulp.max().item()) <= 1
        torch.testing.assert_close(y_t, ref_y, rtol=1e-2, atol=1e-2)
        if emit_mxfp8:
            assert av_t is not None and as_t is not None
            direct_q = quantize_mxfp8_rows_torch(y_t)
            assert torch.equal(
                as_t, direct_q.scale_rows.view(tokens, hidden // 32).view(torch.uint8)
            )
            assert torch.equal(av_t, direct_q.values.view(torch.uint8))
            y_same_group = (
                (y_t.view(torch.uint16) == ref_y.view(torch.uint16))
                .view(tokens, hidden // 32, 32)
                .all(dim=-1)
            )
            assert torch.equal(as_t[y_same_group], ref_as[y_same_group])
            assert torch.equal(
                av_t.view(tokens, hidden // 32, 32)[y_same_group],
                ref_av.view(tokens, hidden // 32, 32)[y_same_group],
            )
        else:
            assert av_t is None and as_t is None

    with PreparationSession(device=device, compile_workers=0, autotune=False) as session:
        operation = PreparedFusedMhcAllReducePostYNorm(
            (x, residual, prev_post, prev_comb),
            weights,
            runtime=rt,
            session=session,
            norm_eps=norm_eps,
            has_addend=has_addend,
            emit_mxfp8=emit_mxfp8,
            release_dependents=True,
        ).functional(session=session)
        assert operation._roce_runner is not None

        # 1. Eager launch (seq=1, slot=1)
        ref = stage_peer_slot(1)
        outputs = operation(
            x, residual, prev_post, prev_comb, pre_mix=pre_mix, input_addend=addend
        )
        torch.cuda.synchronize(device)
        assert_matches(outputs, ref)
        assert int(region.counters_u64[0].item()) == 1

        # 2. CUDA graph capture + repeated replays across slots 0 and 1 (seq=2, 3)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        graph = torch.cuda.CUDAGraph()
        try:
            with session.capture(), torch.cuda.graph(graph, stream=stream):
                graph_outputs = operation(
                    x, residual, prev_post, prev_comb, pre_mix=pre_mix, input_addend=addend
                )
            torch.cuda.synchronize(device)
            session.freeze()

            for seq in (2, 3):
                ref = stage_peer_slot(seq)
                graph_outputs[0].fill_(float("nan"))
                graph_outputs[1].fill_(float("nan"))
                if emit_mxfp8:
                    graph_outputs[2].zero_()
                    graph_outputs[3].zero_()
                graph.replay()
                torch.cuda.synchronize(device)
                assert_matches(graph_outputs, ref)
                assert int(region.counters_u64[0].item()) == seq
        finally:
            graph.reset()


@pytest.mark.parametrize(
    ("tokens", "has_addend", "emit_mxfp8"),
    [
        (1, False, False),
        (1, True, True),
        (4, False, True),
        (4, True, False),
        (5, False, False),
        (7, True, True),
        (8, False, True),
        (8, True, False),
        (16, False, True),
        (16, True, False),
    ],
)
def test_roce_fused_mhc_concurrent_sinkhorn_flag_graph_100_replays(
    tokens: int,
    has_addend: bool,
    emit_mxfp8: bool,
):
    """Concurrent SplitLaggedMHC (aux) + RoceOneshotMhcPostYNorm(wait_sinkhorn_flag=True) over 100 graph replays."""
    if torch.cuda.get_device_capability(0)[0] < 12:
        pytest.skip("fused mHC all-reduce requires SM120 or newer")

    from b12x.norm.mhc import split_lagged_partials_shape
    from b12x.preparation import PreparationSession, load_programs
    from b12x.quantization.mxfp8 import quantize_mxfp8_rows_torch
    from hyperflare_recipes.components.mhc_overlap import SplitLaggedMHC
    from ignition.preparation.scratch import ScratchArena

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    world_size, rank, hca_count = 4, 1, 2
    hidden = 5120
    norm_eps = 1e-6
    rms_eps = 1e-20
    hc_eps = 1e-6
    sinkhorn_iters = 20

    region = _SimulatedRoceRegion(
        world_size=world_size,
        hca_count=hca_count,
        slot_bytes=256 * 1024,
        device=device,
    )
    rt = _build_mock_roce_runtime(region, rank=rank, max_size=256 * 1024)
    gen = torch.Generator(device="cpu").manual_seed(
        8100 + tokens * 17 + int(has_addend) * 5 + int(emit_mxfp8) * 3
    )

    weights = MHCWeights(
        fn=(torch.randn((24, 4 * hidden), generator=gen, dtype=torch.float32) * 0.02).to(device),
        scale=torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device),
        base=(torch.randn((24,), generator=gen, dtype=torch.float32) * 0.1).to(device),
        norm=(0.75 + 0.25 * torch.randn((hidden,), generator=gen)).to(
            dtype=torch.bfloat16, device=device
        ),
    )
    x = torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device)
    addend = (
        torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device)
        if has_addend
        else None
    )
    residual = torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16, device=device)
    dummy_post = torch.ones((tokens, 4), dtype=torch.float32, device=device)
    dummy_comb = torch.eye(4, dtype=torch.float32, device=device).expand(tokens, -1, -1).contiguous()

    ref_sink_runner = _compile_matched_sinkhorn_reference(
        0, hidden, rms_eps, hc_eps, sinkhorn_iters
    )
    load_programs(ref_sink_runner)
    ref_partials = torch.empty(
        split_lagged_partials_shape(tokens, hidden), dtype=torch.float32, device=device
    )
    ref_counter = torch.zeros((1,), dtype=torch.int32, device=device)
    ref_pre = torch.empty((tokens, 4), dtype=torch.float32, device=device)
    ref_post = torch.empty((tokens, 4), dtype=torch.float32, device=device)
    ref_comb = torch.empty((tokens, 4, 4), dtype=torch.float32, device=device)

    def stage_step(seq: int, *, compute_ref: bool):
        slot = seq & 1
        peer_xs = [
            (torch.randn((tokens, hidden), generator=gen) * 0.4).to(torch.bfloat16)
            for _ in range(world_size)
        ]
        add_cpu = (
            (torch.randn((tokens, hidden), generator=gen) * 0.2).to(torch.bfloat16)
            if has_addend
            else None
        )
        res_cpu = (torch.randn((tokens, 4, hidden), generator=gen) * 0.5).to(torch.bfloat16)
        x.copy_(peer_xs[rank])
        if addend is not None:
            addend.copy_(add_cpu)
        residual.copy_(res_cpu)
        effective = [
            _reference_effective(peer_xs[p], add_cpu if p == rank else None)
            for p in range(world_size)
        ]
        for peer in range(world_size):
            if peer == rank:
                continue
            region.write_peer_payload(peer, slot, effective[peer])
            for hca in range(hca_count):
                region.write_peer_flag(peer, slot, hca, seq)
        if not compute_ref:
            torch.cuda.synchronize(device)
            return None
        # Compute sequential unfused reference using the same Sinkhorn kernel + ClusterMhcPostYNorm.
        ref_sink_runner(
            residual,
            weights.fn,
            weights.scale,
            weights.base,
            ref_partials,
            ref_pre,
            ref_post,
            ref_comb,
            arrive_counter=ref_counter,
        )
        reduced = _reference_reduce(effective, torch.bfloat16).to(device)
        ref = _unfused_mhc_post_y_norm_reference(
            reduced,
            residual,
            ref_post,
            ref_comb,
            ref_pre,
            weights.norm,
            norm_eps=norm_eps,
            emit_mxfp8=emit_mxfp8,
            cluster_size=1,
        )
        torch.cuda.synchronize(device)
        return ref

    arena = ScratchArena(device, overlap=True)
    with PreparationSession(device=device, compile_workers=0, autotune=False) as session:
        hc = SplitLaggedMHC(
            (residual,),
            weights,
            session=session,
            workspace=arena,
            rms_eps=rms_eps,
            hc_eps=hc_eps,
            sinkhorn_iters=sinkhorn_iters,
            norm_eps=norm_eps,
            compile_post_y=False,
            emit_done_flag=True,
        ).functional()
        fused = PreparedFusedMhcAllReducePostYNorm(
            (x, residual, dummy_post, dummy_comb),
            weights,
            runtime=rt,
            session=session,
            norm_eps=norm_eps,
            has_addend=has_addend,
            emit_mxfp8=emit_mxfp8,
            release_dependents=True,
            wait_sinkhorn_flag=True,
        ).functional(session=session)
        assert hc.arrive_counter is not None
        assert fused.sinkhorn_done_flag is not None

        def run_boundary():
            pending = hc.start_sinkhorn(
                residual, x, addend, done_flag=fused.sinkhorn_done_flag
            )
            out_t, y_t, av_t, as_t = fused(
                x,
                residual,
                pending.post_out,
                pending.comb_out,
                pre_mix=pending.pre_out,
                input_addend=addend,
                sinkhorn_done_flag=fused.sinkhorn_done_flag,
            )
            hc.finish_sinkhorn(
                pending,
                out_t,
                anchors=(out_t, y_t, *(t for t in (av_t, as_t) if t is not None)),
            )
            return out_t, y_t, av_t, as_t

        # Warmup eager run (seq=1)
        ref_warm = stage_step(1, compute_ref=True)
        warm_out = run_boundary()
        torch.cuda.synchronize(device)
        assert int(fused.sinkhorn_done_flag.item()) == 0
        assert int(hc.arrive_counter.item()) == 0
        assert int(region.counters_u64[0].item()) == 1
        assert torch.equal(warm_out[0].view(torch.uint16), ref_warm[0].view(torch.uint16))

        # Capture into a CUDA graph and replay 100 consecutive times with live mutations.
        cap_stream = torch.cuda.Stream(device=device)
        cap_stream.wait_stream(torch.cuda.current_stream(device))
        graph = torch.cuda.CUDAGraph()
        try:
            with session.capture(), torch.cuda.graph(graph, stream=cap_stream):
                graph_out = run_boundary()
            torch.cuda.synchronize(device)
            session.freeze()

            num_replays = 100
            for idx in range(num_replays):
                seq = 2 + idx
                check_ref = idx < 5 or (idx + 1) % 25 == 0
                ref = stage_step(seq, compute_ref=check_ref)
                graph_out[0].fill_(float("nan"))
                graph_out[1].fill_(float("nan"))
                if emit_mxfp8:
                    graph_out[2].zero_()
                    graph_out[3].zero_()
                with torch.cuda.stream(cap_stream):
                    graph.replay()
                torch.cuda.synchronize(device)
                assert int(fused.sinkhorn_done_flag.item()) == 0
                assert int(hc.arrive_counter.item()) == 0
                assert int(region.counters_u64[0].item()) == seq
                if check_ref:
                    out_t, y_t, av_t, as_t = graph_out
                    ref_out, ref_y, _, _ = ref
                    assert torch.equal(out_t.view(torch.uint16), ref_out.view(torch.uint16))
                    y_ulp = (
                        y_t.view(torch.uint16).to(torch.int32)
                        - ref_y.view(torch.uint16).to(torch.int32)
                    ).abs()
                    assert int(y_ulp.max().item()) <= 1
                    if emit_mxfp8:
                        direct_q = quantize_mxfp8_rows_torch(y_t)
                        assert torch.equal(
                            as_t,
                            direct_q.scale_rows.view(tokens, hidden // 32).view(torch.uint8),
                        )
                        assert torch.equal(av_t, direct_q.values.view(torch.uint8))
        finally:
            graph.reset()


@pytest.mark.parametrize("tokens", [1, 4, 8, 16])
@pytest.mark.parametrize("arrival_order", ["nic_first", "sinkhorn_first"])
def test_roce_fused_mhc_sinkhorn_both_arrival_orders_stress(
    tokens: int,
    arrival_order: str,
):
    """Stress both hardware arrival orders: NIC finishes before Sinkhorn, and Sinkhorn before NIC."""
    if torch.cuda.get_device_capability(0)[0] < 12:
        pytest.skip("fused mHC all-reduce requires SM120 or newer")

    from b12x.norm.mhc import compile_readonly_fn_sinkhorn, split_lagged_partials_shape
    from b12x.preparation import load_programs

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    world_size, rank, hca_count = 4, 0, 2
    hidden = 5120
    norm_eps = 1e-6
    rms_eps = 1e-20
    hc_eps = 1e-6
    sinkhorn_iters = 20

    region = _SimulatedRoceRegion(
        world_size=world_size,
        hca_count=hca_count,
        slot_bytes=256 * 1024,
        device=device,
    )
    rt = _build_mock_roce_runtime(region, rank=rank, max_size=256 * 1024)
    gen = torch.Generator(device="cpu").manual_seed(
        9200 + tokens * 31 + (0 if arrival_order == "nic_first" else 1)
    )

    fn = (torch.randn((24, 4 * hidden), generator=gen, dtype=torch.float32) * 0.02).to(device)
    scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
    bias = (torch.randn((24,), generator=gen, dtype=torch.float32) * 0.1).to(device)
    norm_w = (0.8 + 0.2 * torch.randn((hidden,), generator=gen)).to(
        dtype=torch.bfloat16, device=device
    )

    sink_runner = compile_readonly_fn_sinkhorn(
        0, hidden, rms_eps, hc_eps, sinkhorn_iters, has_done_flag=True
    )
    sink_ref_runner = _compile_matched_sinkhorn_reference(
        0, hidden, rms_eps, hc_eps, sinkhorn_iters
    )
    roce_launcher = roce_prepare_mhc_post_y_norm(
        rt,
        hidden,
        norm_eps,
        torch.bfloat16,
        has_addend=True,
        emit_mxfp8=False,
        release_dependents=True,
        wait_sinkhorn_flag=True,
    )
    load_programs(sink_runner)
    load_programs(sink_ref_runner)
    load_programs(roce_launcher)

    partials = torch.empty(
        split_lagged_partials_shape(tokens, hidden), dtype=torch.float32, device=device
    )
    arrive_counter = torch.zeros((1,), dtype=torch.int32, device=device)
    done_flag = torch.zeros((1,), dtype=torch.int32, device=device)
    pre_out = torch.empty((tokens, 4), dtype=torch.float32, device=device)
    post_out = torch.empty((tokens, 4), dtype=torch.float32, device=device)
    comb_out = torch.empty((tokens, 4, 4), dtype=torch.float32, device=device)
    ref_pre = torch.empty_like(pre_out)
    ref_post = torch.empty_like(post_out)
    ref_comb = torch.empty_like(comb_out)
    ref_counter = torch.zeros((1,), dtype=torch.int32, device=device)

    x = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
    addend = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
    residual = torch.empty((tokens, 4, hidden), dtype=torch.bfloat16, device=device)
    out = torch.empty((tokens, 4, hidden), dtype=torch.bfloat16, device=device)
    y = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)

    main_stream = torch.cuda.Stream(device=device)
    aux_stream = torch.cuda.Stream(device=device)

    iterations = 12
    for seq in range(1, iterations + 1):
        slot = seq & 1
        peer_xs = [
            (torch.randn((tokens, hidden), generator=gen) * 0.4).to(torch.bfloat16)
            for _ in range(world_size)
        ]
        add_cpu = (torch.randn((tokens, hidden), generator=gen) * 0.2).to(torch.bfloat16)
        res_cpu = (torch.randn((tokens, 4, hidden), generator=gen) * 0.5).to(torch.bfloat16)
        x.copy_(peer_xs[rank])
        addend.copy_(add_cpu)
        residual.copy_(res_cpu)
        effective = [
            _reference_effective(peer_xs[p], add_cpu if p == rank else None)
            for p in range(world_size)
        ]
        for peer in range(world_size):
            if peer == rank:
                continue
            region.write_peer_payload(peer, slot, effective[peer])

        # Reference computed sequentially before concurrent launch.
        sink_ref_runner(
            residual,
            fn,
            scale,
            bias,
            partials,
            ref_pre,
            ref_post,
            ref_comb,
            arrive_counter=ref_counter,
        )
        reduced = _reference_reduce(effective, torch.bfloat16).to(device)
        ref_out, ref_y, _, _ = _unfused_mhc_post_y_norm_reference(
            reduced,
            residual,
            ref_post,
            ref_comb,
            ref_pre,
            norm_w,
            norm_eps=norm_eps,
            emit_mxfp8=False,
            cluster_size=1,
        )
        pre_out.fill_(float("nan"))
        post_out.fill_(float("nan"))
        comb_out.fill_(float("nan"))
        out.fill_(float("nan"))
        y.fill_(float("nan"))
        torch.cuda.synchronize(device)

        responder_thread = None
        if arrival_order == "nic_first":
            # Pre-satisfy peer host flags so RoCE NIC poll completes in ~1 us,
            # forcing block 0 to spin on sinkhorn_done_flag while aux delays Sinkhorn.
            for peer in range(world_size):
                if peer == rank:
                    continue
                for hca in range(hca_count):
                    region.write_peer_flag(peer, slot, hca, seq)
        else:
            # Delay NIC completion by 250 us after doorbell so Sinkhorn finishes and
            # writes done_flag=1 well before NIC flags arrive.
            def _delayed_nic(expected_seq: int, expected_slot: int) -> None:
                deadline = time.monotonic() + 2.0
                while int(region.ctrl_u64[0]) != expected_seq:
                    if time.monotonic() > deadline:
                        return
                    time.sleep(0.00005)
                time.sleep(0.00025)
                for peer in range(world_size):
                    if peer == rank:
                        continue
                    for hca in range(hca_count):
                        region.write_peer_flag(peer, expected_slot, hca, expected_seq)

            responder_thread = threading.Thread(
                target=_delayed_nic, args=(seq, slot), daemon=True
            )
            responder_thread.start()

        aux_stream.wait_stream(main_stream)
        with torch.cuda.stream(aux_stream):
            if arrival_order == "nic_first":
                # Force Sinkhorn to lag behind the 0-us NIC poll by ~50-100 us.
                torch.cuda._sleep(100_000)
            sink_runner(
                residual,
                fn,
                scale,
                bias,
                partials,
                pre_out,
                post_out,
                comb_out,
                stream=aux_stream,
                arrive_counter=arrive_counter,
                done_flag=done_flag,
            )
        with torch.cuda.stream(main_stream):
            roce_all_reduce_mhc_post_y_norm(
                rt,
                x,
                residual,
                post_out,
                comb_out,
                pre_out,
                norm_w,
                out,
                y,
                norm_eps=norm_eps,
                input_addend=addend,
                emit_mxfp8=False,
                release_dependents=True,
                sinkhorn_done_flag=done_flag,
                stream=main_stream,
                launcher=roce_launcher,
            )
        main_stream.wait_stream(aux_stream)
        torch.cuda.synchronize(device)
        if responder_thread is not None:
            responder_thread.join(timeout=2.0)
            assert not responder_thread.is_alive()

        assert int(done_flag.item()) == 0
        assert int(arrive_counter.item()) == 0
        assert int(region.counters_u64[0].item()) == seq
        assert torch.equal(out.view(torch.uint16), ref_out.view(torch.uint16))
        y_ulp = (
            y.view(torch.uint16).to(torch.int32)
            - ref_y.view(torch.uint16).to(torch.int32)
        ).abs()
        assert int(y_ulp.max().item()) <= 1


def test_roce_fused_mhc_sinkhorn_torch_compile_graph_replay():
    """Verify SplitLaggedMHC + RoCE wait_sinkhorn_flag works under torch.compile(fullgraph=True) + CUDA graph."""
    if torch.cuda.get_device_capability(0)[0] < 12:
        pytest.skip("fused mHC all-reduce requires SM120 or newer")

    from b12x.preparation import PreparationSession
    from hyperflare_recipes.components.mhc_overlap import SplitLaggedMHC
    from ignition.preparation.scratch import ScratchArena

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    world_size, rank, hca_count = 4, 2, 2
    tokens, hidden = 4, 5120
    norm_eps = 1e-6

    region = _SimulatedRoceRegion(
        world_size=world_size, hca_count=hca_count, slot_bytes=256 * 1024, device=device
    )
    rt = _build_mock_roce_runtime(region, rank=rank, max_size=256 * 1024)
    gen = torch.Generator(device="cpu").manual_seed(9601)
    weights = MHCWeights(
        fn=(torch.randn((24, 4 * hidden), generator=gen, dtype=torch.float32) * 0.02).to(device),
        scale=torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device),
        base=(torch.randn((24,), generator=gen, dtype=torch.float32) * 0.1).to(device),
        norm=(0.75 + 0.25 * torch.randn((hidden,), generator=gen)).to(
            dtype=torch.bfloat16, device=device
        ),
    )
    x = torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device)
    residual = torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16, device=device)
    dummy_post = torch.ones((tokens, 4), dtype=torch.float32, device=device)
    dummy_comb = torch.eye(4, dtype=torch.float32, device=device).expand(tokens, -1, -1).contiguous()

    def stage(seq: int):
        slot = seq & 1
        peer_xs = [
            (torch.randn((tokens, hidden), generator=gen) * 0.4).to(torch.bfloat16)
            for _ in range(world_size)
        ]
        x.copy_(peer_xs[rank])
        residual.copy_((torch.randn((tokens, 4, hidden), generator=gen) * 0.5).to(torch.bfloat16))
        for peer in range(world_size):
            if peer == rank:
                continue
            region.write_peer_payload(peer, slot, peer_xs[peer])
            for hca in range(hca_count):
                region.write_peer_flag(peer, slot, hca, seq)
        torch.cuda.synchronize(device)

    arena = ScratchArena(device, overlap=True)
    with PreparationSession(device=device, compile_workers=0, autotune=False) as session:
        hc = SplitLaggedMHC(
            (residual,),
            weights,
            session=session,
            workspace=arena,
            rms_eps=1e-20,
            hc_eps=1e-6,
            sinkhorn_iters=20,
            norm_eps=norm_eps,
            compile_post_y=False,
            emit_done_flag=True,
        ).functional()
        fused = PreparedFusedMhcAllReducePostYNorm(
            (x, residual, dummy_post, dummy_comb),
            weights,
            runtime=rt,
            session=session,
            norm_eps=norm_eps,
            has_addend=False,
            emit_mxfp8=True,
            release_dependents=True,
            wait_sinkhorn_flag=True,
        ).functional(session=session)

        def step(x_, res_):
            pending = hc.start_sinkhorn(res_, x_, done_flag=fused.sinkhorn_done_flag)
            out_t, y_t, av_t, as_t = fused(
                x_,
                res_,
                pending.post_out,
                pending.comb_out,
                pre_mix=pending.pre_out,
                sinkhorn_done_flag=fused.sinkhorn_done_flag,
            )
            hc.finish_sinkhorn(pending, out_t, anchors=(out_t, y_t, av_t, as_t))
            return out_t, y_t, av_t, as_t

        compiled = torch.compile(step, backend="eager", fullgraph=True)

        # Warmup eager & compiled
        stage(1)
        out_eager = step(x, residual)
        torch.cuda.synchronize(device)
        assert int(fused.sinkhorn_done_flag.item()) == 0
        assert int(hc.arrive_counter.item()) == 0

        # Replay same payload via compiled path (seq=2) and check bit-exact match!
        for peer in range(world_size):
            if peer == rank:
                continue
            src_slot, dst_slot = 1, 0
            nbytes = tokens * hidden * 2
            src_off = region.layout.recv_off + (peer * 2 + src_slot) * region.slot_bytes
            dst_off = region.layout.recv_off + (peer * 2 + dst_slot) * region.slot_bytes
            region.region[dst_off : dst_off + nbytes].copy_(
                region.region[src_off : src_off + nbytes]
            )
            for hca in range(hca_count):
                region.write_peer_flag(peer, dst_slot, hca, 2)
        out_comp = compiled(x, residual)
        torch.cuda.synchronize(device)
        for a, b in zip(out_comp, out_eager, strict=True):
            assert torch.equal(a, b)
        assert int(fused.sinkhorn_done_flag.item()) == 0
        assert int(hc.arrive_counter.item()) == 0

        # Capture compiled function into CUDA graph and replay 20 times.
        cap_stream = torch.cuda.Stream(device=device)
        cap_stream.wait_stream(torch.cuda.current_stream(device))
        graph = torch.cuda.CUDAGraph()
        try:
            with session.capture(), torch.cuda.graph(graph, stream=cap_stream):
                g_out = compiled(x, residual)
            torch.cuda.synchronize(device)
            session.freeze()
            for idx in range(20):
                seq = 3 + idx
                stage(seq)
                with torch.cuda.stream(cap_stream):
                    graph.replay()
                torch.cuda.synchronize(device)
                assert int(fused.sinkhorn_done_flag.item()) == 0
                assert int(hc.arrive_counter.item()) == 0
                assert int(region.counters_u64[0].item()) == seq
                assert torch.isfinite(g_out[0].float()).all()
                assert torch.isfinite(g_out[1].float()).all()
        finally:
            graph.reset()


def test_roce_fused_mhc_wait_sinkhorn_flag_launcher_validation_and_sm_guard(monkeypatch):
    """Verify wait_sinkhorn_flag launcher validates address alignment and grid_x + 1 SM headroom."""
    if torch.cuda.get_device_capability(0)[0] < 12:
        pytest.skip("fused mHC all-reduce requires SM120 or newer")

    from hyperflare_recipes.components import _roce_mhc_post_y_norm_cute as cute_mod

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    launcher_wait = get_launcher(
        4, 0, 5120, 1e-6, torch.bfloat16, 2, 128, 0, wait_sinkhorn_flag=True
    )
    launcher_nowait = get_launcher(
        4, 0, 5120, 1e-6, torch.bfloat16, 2, 128, 0, wait_sinkhorn_flag=False
    )

    dummy_args = (
        0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000, 0x7000, 0x8000,
        4, 4 * 5120 * 2,
        0x10000, 0x20000, 0x30000, 0x40000, 256 * 1024,
        0x50000, 0x50020, 0x50040, 0x50060, 0x50080,
        1000, 4,
    )
    with pytest.raises(ValueError, match="non-zero 4-byte aligned sinkhorn_done_flag_address"):
        launcher_wait(*dummy_args, sinkhorn_done_flag_address=0)
    with pytest.raises(ValueError, match="non-zero 4-byte aligned sinkhorn_done_flag_address"):
        launcher_wait(*dummy_args, sinkhorn_done_flag_address=0x1002)
    with pytest.raises(ValueError, match="does not accept sinkhorn_done_flag_address"):
        launcher_nowait(*dummy_args, sinkhorn_done_flag_address=0x1000)
    with pytest.raises(ValueError, match="power-of-two grid_x"):
        launcher_nowait(*dummy_args[:-1], 3)

    recorded_min_sms: list[int] = []

    def _spy_require_min_sms(min_sms: int, **kwargs):
        recorded_min_sms.append(int(min_sms))
        raise RuntimeError("stop-before-raw-launch")

    monkeypatch.setattr(cute_mod, "require_min_compute_sms", _spy_require_min_sms)
    with pytest.raises(RuntimeError, match="stop-before-raw-launch"):
        launcher_wait(*dummy_args, sinkhorn_done_flag_address=0x1000)
    with pytest.raises(RuntimeError, match="stop-before-raw-launch"):
        launcher_nowait(*dummy_args)
    assert recorded_min_sms == [5, 4]


@pytest.mark.parametrize(
    ("tokens", "max_blocks", "expected_grid"),
    [
        (1, 1, 1),
        (1, DEFAULT_BLOCKS, 8),
        (8, DEFAULT_BLOCKS, 8),
    ],
)
@pytest.mark.parametrize("wait_sinkhorn_flag", [False, True])
def test_roce_fused_mhc_l2_prefetch_parity_and_cuda_graph_cuda(
    tokens: int, max_blocks: int, expected_grid: int, wait_sinkhorn_flag: bool
):
    """Verify paced TMA L2 prefetch inside RoceOneshotMhcPostYNorm for both gdim=1 and gdim=8."""
    if torch.cuda.get_device_capability(0)[0] < 12:
        pytest.skip("Blackwell TMA L2 prefetch requires SM120 or newer")

    from b12x.preparation import PreparationSession
    from ignition.preparation.scratch import ScratchArena

    from hyperflare_recipes.components.mhc_overlap import SplitLaggedMHC

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    world_size = 4
    rank = 1
    hca_count = 2
    hidden = 5120
    norm_eps = 1e-6

    assert _mhc_grid_blocks(tokens, max_blocks, has_l2_prefetch=True) == expected_grid
    slot_bytes = ((tokens * hidden * 2 + 4095) // 4096) * 4096
    region = _SimulatedRoceRegion(
        world_size=world_size,
        hca_count=hca_count,
        slot_bytes=slot_bytes,
        max_blocks=max_blocks,
        device=device,
    )
    rt = _build_mock_roce_runtime(region, rank=rank, max_size=slot_bytes)

    gen = torch.Generator(device="cpu").manual_seed(4100 + tokens * 13 + int(wait_sinkhorn_flag))
    norm_weight = (0.75 + 0.25 * torch.randn(hidden, generator=gen)).to(
        dtype=torch.bfloat16, device=device
    )
    weights = MHCWeights(
        fn=(0.02 * torch.randn((24, 4 * hidden), generator=gen)).to(dtype=torch.float32, device=device),
        scale=torch.full((3,), 0.1, dtype=torch.float32, device=device),
        base=torch.zeros((24,), dtype=torch.float32, device=device),
        norm=norm_weight,
    )
    # Realistic prefetch tensors (including a strided MXFP8Rows-like physical view).
    pf0 = torch.randint(0, 255, (1536, 5120), dtype=torch.uint8, device=device)
    pf1 = torch.randint(0, 255, (1, 12, 40, 32, 4, 4), dtype=torch.uint8, device=device)
    pf2 = torch.randint(0, 255, (2048, 5120), dtype=torch.uint8, device=device)

    raw_inputs = [
        torch.randn((tokens, hidden), generator=gen, dtype=torch.float32).to(torch.bfloat16)
        for _ in range(world_size)
    ]
    x_local = raw_inputs[rank].to(device)
    residual = torch.randn((tokens, 4, hidden), generator=gen).to(dtype=torch.bfloat16, device=device)
    x_reduced_ref = _reference_reduce(raw_inputs, torch.bfloat16).to(device)

    def stage_peers(seq: int) -> None:
        slot = seq & 1
        for peer in range(world_size):
            if peer == rank:
                continue
            region.write_peer_payload(peer, slot, raw_inputs[peer])
            for hca in range(hca_count):
                region.write_peer_flag(peer, slot, hca, seq)

    arena = ScratchArena(device, overlap=True)
    with PreparationSession(device=device, compile_workers=0, autotune=False) as session:
        hc = SplitLaggedMHC(
            (residual,),
            weights,
            session=session,
            workspace=arena,
            rms_eps=norm_eps,
            norm_eps=norm_eps,
            hc_eps=1e-6,
            sinkhorn_iters=20,
            compile_post_y=False,
            emit_done_flag=wait_sinkhorn_flag,
        ).functional()
        fused = PreparedFusedMhcAllReducePostYNorm(
            (x_local, residual, torch.zeros((tokens, 4), device=device), torch.zeros((tokens, 4, 4), device=device)),
            weights,
            runtime=rt,
            session=session,
            norm_eps=norm_eps,
            has_addend=False,
            emit_mxfp8=True,
            release_dependents=True,
            wait_sinkhorn_flag=wait_sinkhorn_flag,
        ).functional(session=session)
        assert fused.set_l2_prefetch_tensors((pf0, pf1, pf2)) is True

        def step(x_, res_):
            if wait_sinkhorn_flag:
                pending = hc.start_sinkhorn(res_, x_, done_flag=fused.sinkhorn_done_flag)
                out_t, y_t, av_t, as_t = fused(
                    x_,
                    res_,
                    pending.post_out,
                    pending.comb_out,
                    pre_mix=pending.pre_out,
                    sinkhorn_done_flag=fused.sinkhorn_done_flag,
                )
                hc.finish_sinkhorn(pending, out_t, anchors=(out_t, y_t, av_t, as_t))
                return out_t, y_t, av_t, as_t, pending.post_out, pending.comb_out, pending.pre_out
            pending = hc.start_sinkhorn(res_, x_)
            post_t, comb_t, pre_t = hc.finish_sinkhorn(pending, x_)
            out_t, y_t, av_t, as_t = fused(x_, res_, post_t, comb_t, pre_mix=pre_t)
            return out_t, y_t, av_t, as_t, post_t, comb_t, pre_t

        compiled = torch.compile(step, backend="eager", fullgraph=True)

        stage_peers(1)
        out_t, y_t, av_t, as_t, post_t, comb_t, pre_t = compiled(x_local, residual)
        torch.cuda.synchronize(device)

        ref_out, ref_y, ref_av, ref_as = _unfused_mhc_post_y_norm_reference(
            x_reduced_ref,
            residual,
            post_t,
            comb_t,
            pre_t,
            norm_weight,
            norm_eps=norm_eps,
            emit_mxfp8=True,
            cluster_size=1,
        )
        torch.cuda.synchronize(device)
        assert torch.equal(out_t.view(torch.uint16), ref_out.view(torch.uint16))
        assert torch.equal(y_t.view(torch.uint16), ref_y.view(torch.uint16))
        assert torch.equal(av_t, ref_av)
        assert torch.equal(as_t, ref_as)
        assert int(region.counters_u64[1].item()) == 0

        # Capture compiled path into a CUDA graph and replay 5 times.
        cap_stream = torch.cuda.Stream(device=device)
        cap_stream.wait_stream(torch.cuda.current_stream(device))
        graph = torch.cuda.CUDAGraph()
        try:
            with session.capture(), torch.cuda.graph(graph, stream=cap_stream):
                g_res = compiled(x_local, residual)
            torch.cuda.synchronize(device)
            session.freeze()
            for idx in range(5):
                seq = 2 + idx
                stage_peers(seq)
                with torch.cuda.stream(cap_stream):
                    graph.replay()
                torch.cuda.synchronize(device)
                assert int(region.counters_u64[0].item()) == seq
                assert torch.equal(g_res[0].view(torch.uint16), ref_out.view(torch.uint16))
                assert torch.equal(g_res[1].view(torch.uint16), ref_y.view(torch.uint16))
        finally:
            graph.reset()


@pytest.mark.parametrize("tokens", [1, 8])
def test_roce_fused_mhc_l2_prefetch_timeout_no_deadlock_cuda(tokens: int):
    """Verify L2 prefetch worker warps/blocks exit cleanly without deadlock on RDMA timeout."""
    if torch.cuda.get_device_capability(0)[0] < 12:
        pytest.skip("Blackwell TMA L2 prefetch requires SM120 or newer")

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    hidden = 5120
    slot_bytes = ((tokens * hidden * 2 + 4095) // 4096) * 4096
    region = _SimulatedRoceRegion(
        world_size=4, hca_count=2, slot_bytes=slot_bytes, max_blocks=DEFAULT_BLOCKS, device=device
    )
    launcher = get_launcher(
        4, 0, hidden, 1e-6, torch.bfloat16, region.layout.slots, region.layout.flag_stride, 0,
        has_addend=False, emit_mxfp8=False, release_dependents=False, has_l2_prefetch=True,
    )
    x = torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device)
    res = torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16, device=device)
    post = torch.zeros((tokens, 4), dtype=torch.float32, device=device)
    comb = torch.zeros((tokens, 4, 4), dtype=torch.float32, device=device)
    pre_mix = torch.zeros((tokens, 4), dtype=torch.float32, device=device)
    norm_w = torch.ones((hidden,), dtype=torch.bfloat16, device=device)
    out = torch.empty_like(res)
    y = torch.empty_like(x)
    pf0 = torch.zeros((2048, 5120), dtype=torch.uint8, device=device)
    grid_x = _mhc_grid_blocks(tokens, DEFAULT_BLOCKS)
    stage_c, tail_c = region.counter_addresses(grid_x)

    # Deliberately do NOT stage peer flags: tiny spin_limit triggers timeout; prefetch workers must exit!
    launcher(
        x.data_ptr(), res.data_ptr(), post.data_ptr(), comb.data_ptr(), pre_mix.data_ptr(),
        norm_w.data_ptr(), out.data_ptr(), y.data_ptr(),
        tokens, tokens * hidden * 2,
        region.recv_base, region.flag_base, region.send_base, region.ctrl_base, slot_bytes,
        region.epoch_address, stage_c, tail_c, region.ready_address, region.poison_address,
        64, grid_x,
        pf0_address=pf0.data_ptr(), pf0_nbytes=pf0.nbytes,
    )
    torch.cuda.synchronize(device)
    assert int(region.counters_u64[1].item()) != 0


def test_standalone_l2_prefetch_side_stream_cuda_graph_and_compile():
    """Verify PreparedL2Prefetch compiles under torch.compile(fullgraph=True) and replays in a CUDA graph."""
    if torch.cuda.get_device_capability(0)[0] < 12:
        pytest.skip("Blackwell TMA L2 prefetch requires SM120 or newer")

    from b12x.preparation import PreparationSession

    from hyperflare_recipes.components._l2_prefetch_cute import PreparedL2Prefetch

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    # Include a non-contiguous 3D MXFP8Rows.values-style physical view.
    w0_phys = torch.randint(0, 255, (1, 1024, 5120), dtype=torch.uint8, device=device)
    w0_strided = w0_phys.permute(1, 2, 0)
    w1_phys = torch.randint(0, 255, (1, 8, 40, 32, 4, 4), dtype=torch.uint8, device=device)
    w1_strided = w1_phys.permute(3, 4, 1, 5, 2, 0)
    anchor = torch.ones((4, 64), dtype=torch.bfloat16, device=device)

    with PreparationSession(device=device, compile_workers=0, autotune=False) as session:
        pf = PreparedL2Prefetch(
            (w0_strided, w1_strided),
            device=device,
            max_ns=10_000,
            purpose="ds41-l2-prefetch",
            session=session,
        )
        assert pf.active is True
        assert pf.low_priority is True
        assert pf.purpose == "ds41-l2-prefetch"
        assert len(pf.tensors) == 2

        def step(x):
            pending = pf.start(x)
            y = x + 1.0
            pf.finish(pending, x, (y,))
            return y

        compiled = torch.compile(step, backend="eager", fullgraph=True)
        out_eager = compiled(anchor)
        torch.cuda.synchronize(device)
        assert torch.equal(out_eager, anchor + 1.0)

        cap_stream = torch.cuda.Stream(device=device)
        cap_stream.wait_stream(torch.cuda.current_stream(device))
        graph = torch.cuda.CUDAGraph()
        try:
            with session.capture(), torch.cuda.graph(graph, stream=cap_stream):
                g_out = compiled(anchor)
            torch.cuda.synchronize(device)
            session.freeze()
            for _ in range(5):
                with torch.cuda.stream(cap_stream):
                    graph.replay()
            torch.cuda.synchronize(device)
            assert torch.equal(g_out, anchor + 1.0)
        finally:
            graph.reset()


def test_fused_mhc_abi16_single_compiled_kernel_reuses_cubin_across_2_and_1_rails(monkeypatch):
    """One compiled ABI-16 fused mHC launcher runs bit-identically on 2-rail and 1-rail regions."""
    if torch.cuda.get_device_capability(0)[0] < 12:
        pytest.skip("fused mHC all-reduce requires SM120 or newer")

    from b12x._lib import compiler as b12x_compiler

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    world_size = 4
    rank = 1
    hidden = 5120
    tokens = 1
    norm_eps = 1e-6
    nbytes = tokens * hidden * 2
    grid_blocks = _mhc_grid_blocks(tokens, DEFAULT_BLOCKS)
    assert grid_blocks == 1

    region_2rail = _SimulatedRoceRegion(
        world_size=world_size, hca_count=2, device=device
    )
    region_1rail = _SimulatedRoceRegion(
        world_size=world_size, hca_count=1, device=device
    )

    launcher = get_launcher(
        world_size,
        rank,
        hidden,
        norm_eps,
        torch.bfloat16,
        region_2rail.layout.slots,
        region_2rail.layout.flag_stride,
        0,
        has_addend=False,
        emit_mxfp8=False,
        release_dependents=False,
        use_pdl=True,
    )

    gen = torch.Generator(device="cpu").manual_seed(1616)
    raw_inputs = [
        torch.randn((tokens, hidden), generator=gen).to(torch.bfloat16)
        for _ in range(world_size)
    ]
    res = torch.randn((tokens, 4, hidden), generator=gen).to(torch.bfloat16).to(device)
    prev_post = torch.randn((tokens, 4), generator=gen, dtype=torch.float32).to(device)
    prev_comb = torch.randn((tokens, 4, 4), generator=gen, dtype=torch.float32).to(device)
    pre_mix = torch.randn((tokens, 4), generator=gen, dtype=torch.float32).to(device)
    norm_w = (0.75 + 0.25 * torch.randn((hidden,), generator=gen)).to(
        dtype=torch.bfloat16, device=device
    )
    x_gpu = raw_inputs[rank].to(device)

    # 1. Run on 2-rail region (both hca=0 and hca=1 flags set).
    for peer in range(world_size):
        if peer == rank:
            continue
        region_2rail.write_peer_payload(peer, 1, raw_inputs[peer])
        region_2rail.write_peer_flag(peer, 1, 0, 1)
        region_2rail.write_peer_flag(peer, 1, 1, 1)
    out_2rail = torch.empty_like(res)
    y_2rail = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
    s2, t2 = region_2rail.counter_addresses(grid_blocks)
    launcher(
        x_gpu.data_ptr(), res.data_ptr(), prev_post.data_ptr(), prev_comb.data_ptr(),
        pre_mix.data_ptr(), norm_w.data_ptr(), out_2rail.data_ptr(), y_2rail.data_ptr(),
        tokens, nbytes,
        region_2rail.recv_base, region_2rail.flag_base, region_2rail.send_base,
        region_2rail.ctrl_base, region_2rail.slot_bytes,
        region_2rail.epoch_address, s2, t2, region_2rail.ready_address,
        region_2rail.poison_address, 100_000, grid_blocks,
    )
    torch.cuda.synchronize(device)
    assert int(region_2rail.ctrl_u64[1]) == 0
    assert int(region_2rail.counters_u64[0].item()) == 1

    # 2. Forbid compilation and replay the exact same launcher on a 1-rail region
    #    (CTRL16_ACTIVE_RAILS == 1, writing only hca=0 flags while leaving hca=1 at 0).
    def _forbid_compile(*args, **kwargs):
        raise AssertionError("ABI-16 launcher must not recompile when switching 2-rail -> 1-rail")

    monkeypatch.setattr(b12x_compiler, "compile", _forbid_compile)
    for peer in range(world_size):
        if peer == rank:
            continue
        region_1rail.write_peer_payload(peer, 1, raw_inputs[peer])
        region_1rail.write_peer_flag(peer, 1, 0, 1)
    out_1rail = torch.empty_like(res)
    y_1rail = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
    s1, t1 = region_1rail.counter_addresses(grid_blocks)
    launcher(
        x_gpu.data_ptr(), res.data_ptr(), prev_post.data_ptr(), prev_comb.data_ptr(),
        pre_mix.data_ptr(), norm_w.data_ptr(), out_1rail.data_ptr(), y_1rail.data_ptr(),
        tokens, nbytes,
        region_1rail.recv_base, region_1rail.flag_base, region_1rail.send_base,
        region_1rail.ctrl_base, region_1rail.slot_bytes,
        region_1rail.epoch_address, s1, t1, region_1rail.ready_address,
        region_1rail.poison_address, 100_000, grid_blocks,
    )
    torch.cuda.synchronize(device)
    assert int(region_1rail.ctrl_u64[1]) == 0
    assert int(region_1rail.counters_u64[0].item()) == 1
    assert torch.equal(out_1rail.cpu().view(torch.uint8), out_2rail.cpu().view(torch.uint8))
    assert torch.equal(y_1rail.cpu().view(torch.uint8), y_2rail.cpu().view(torch.uint8))

    # 3. Verify a 2-rail region with only hca=0 flags still times out waiting on rail 1.
    region_2rail_miss = _SimulatedRoceRegion(
        world_size=world_size, hca_count=2, device=device
    )
    for peer in range(world_size):
        if peer == rank:
            continue
        region_2rail_miss.write_peer_payload(peer, 1, raw_inputs[peer])
        region_2rail_miss.write_peer_flag(peer, 1, 0, 1)
    out_miss = torch.full_like(res, 5.0)
    y_miss = torch.full((tokens, hidden), 5.0, dtype=torch.bfloat16, device=device)
    sm, tm = region_2rail_miss.counter_addresses(grid_blocks)
    launcher(
        x_gpu.data_ptr(), res.data_ptr(), prev_post.data_ptr(), prev_comb.data_ptr(),
        pre_mix.data_ptr(), norm_w.data_ptr(), out_miss.data_ptr(), y_miss.data_ptr(),
        tokens, nbytes,
        region_2rail_miss.recv_base, region_2rail_miss.flag_base, region_2rail_miss.send_base,
        region_2rail_miss.ctrl_base, region_2rail_miss.slot_bytes,
        region_2rail_miss.epoch_address, sm, tm, region_2rail_miss.ready_address,
        region_2rail_miss.poison_address, 64, grid_blocks,
    )
    torch.cuda.synchronize(device)
    assert int(region_2rail_miss.ctrl_u64[1]) == 1
    assert int(region_2rail_miss.ctrl_u32[13]) == 1
    assert int(region_2rail_miss.counters_u64[0].item()) == 0
