# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Lagged residual mixing for a single SM120 device, one to sixteen tokens."""

from functools import cache
from hashlib import sha256
from pathlib import Path

import torch
from ignition.preparation.persistent import persistent_zeros

from hyperflare_recipes.components.collectives import order_barrier
from hyperflare_recipes.components.mhc_overlap import PendingMHCSinkhorn, SplitLaggedMHC


@cache
def _build():
    from torch.utils.cpp_extension import load

    source = Path(__file__).parent / "csrc/cluster_mhc.cu"
    digest = sha256(source.read_bytes()).hexdigest()[:16]
    load(
        name=f"flare_cluster_mhc_{digest}",
        sources=[str(source)],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++20",
            "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",
            "-gencode=arch=compute_120a,code=sm_120a",
        ],
        is_python_module=False,
    )

    @torch.library.register_fake("flare::cluster_mix_out")
    def mix_meta(x, r, post, comb, inc, norm, norm_eps, out, y, addend=None):
        return None

    @torch.library.register_fake("flare::cluster_mix_encoded_out")
    def encoded_meta(x, r, post, comb, inc, norm, norm_eps, out, y, values, compact, mma, addend=None):
        return None

    @torch.library.register_fake("flare::cluster_coefficients_out")
    def coefficients_meta(r, fn, scale, bias, rms_eps, eps, partials, arrived, pre, post, comb, reset_arrived=True):
        return None


@torch.library.custom_op(
    "flare::start_cluster_coefficients", mutates_args=("partials", "arrived", "pre", "post", "comb")
)
def _start(
    residual: torch.Tensor,
    trigger: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor,
    rms_eps: float,
    eps: float,
    partials: torch.Tensor,
    arrived: torch.Tensor,
    pre: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    stream: int,
) -> None:
    auxiliary = torch.cuda.ExternalStream(stream, device=residual.device)
    auxiliary.wait_stream(torch.cuda.current_stream(residual.device))
    with torch.cuda.stream(auxiliary):
        torch.ops.flare.cluster_coefficients_out(
            residual, fn, scale, bias, rms_eps, eps, partials, arrived, pre, post, comb, False
        )


@_start.register_fake
def _fake_start(residual, trigger, fn, scale, bias, rms_eps, eps, partials, arrived, pre, post, comb, stream):
    pass


class ClusterLaggedMHC(SplitLaggedMHC):
    """Use the split stream and join contract with call-local partials and arrival count."""

    use_b12x_counter = False
    accepts_local_addend = True

    def __init__(self, inputs, weights, **kwargs):
        super().__init__(inputs, weights, **kwargs)
        if (self.pre_only or self.hidden != 5120 or not 1 <= self.tokens <= 16
                or self.sinkhorn_iters != 20 or weights.norm.dtype != torch.bfloat16
                or self.experts is not None or self.emit_mxfp8 or self.emit_done_flag
                or torch.cuda.get_device_capability(self.device) != (12, 0)):
            raise ValueError("cluster mHC requires SM120 BF16 post/pre, 1..16 rows, 5120 columns, 20 iterations")
        self.arrive_counter = persistent_zeros((1,), torch.int32, self.device)
        _build()

    def __setstate__(self, state):
        self.__dict__.update(state)
        # A compile worker restores the layer without preparing it first.
        if getattr(state.get("device"), "type", None) == "cuda":
            _build()

    def _finalize(self):
        projection = self.dense_projection
        layout = getattr(projection, "encoded_layout", None)
        if (
            getattr(projection, "quantizer_plan", None) is not None
            and getattr(projection, "mxfp8_min_amax", None) == 1e-4
            and layout == (
                ((self.tokens, 5120), torch.float8_e4m3fn),
                ((1, self.tokens, 160), torch.uint8),
                ((1, 1, 40, 32, 4, 4), torch.uint8),
            )
        ):
            self.emit_mxfp8_dense = True
            self.dense_encoded_layout = layout
        self.dense_projection = None
        self._finalized = True

    def post_y_norm(self, x, residual, prev_post, prev_comb, *, pre_mix, mma_pads=None, input_addend=None):
        # Avoid empty_like FX edges from inputs that later undergo mutation or order barriers.
        out = torch.empty(residual.shape, dtype=residual.dtype, device=residual.device)
        y = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        if self.emit_mxfp8_dense:
            # The kernel fills every padded scale with 127. Keep these bases
            # private so a caller's shared zero-padded tiles stay intact.
            bases = tuple(
                torch.empty(shape, dtype=dtype, device=x.device) for shape, dtype in self.dense_encoded_layout
            )
            torch.ops.flare.cluster_mix_encoded_out(
                x, residual, prev_post, prev_comb, pre_mix, self.weights.norm, self.norm_eps, out, y, *bases, input_addend
            )
            return out, y, bases, None
        torch.ops.flare.cluster_mix_out(
            x, residual, prev_post, prev_comb, pre_mix, self.weights.norm, self.norm_eps, out, y, input_addend
        )
        return out, y, None, None

    def start_sinkhorn(self, residual_out, trigger, *, anchors=()):
        rows = self.tokens
        device = residual_out.device
        partials = torch.empty((rows, 16, 32), dtype=torch.float32, device=device)
        arrived = self.arrive_counter
        pre = torch.empty((rows, 4), dtype=torch.float32, device=device)
        post = torch.empty((rows, 4), dtype=torch.float32, device=device)
        comb = torch.empty((rows, 4, 4), dtype=torch.float32, device=device)
        _start(
            residual_out, trigger, self.weights.fn, self.weights.scale, self.weights.base,
            self.rms_eps, self.hc_eps, partials, arrived, pre, post, comb, self.stream_handle,
        )
        order_barrier(trigger, [pre])
        for anchor in anchors:
            order_barrier(anchor, [pre])
        return PendingMHCSinkhorn(residual_out, partials, pre, post, comb, arrive_counter=arrived)
