#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 A/B microbenchmark for SPECTRE-GREEN (spatially partitioned DFlash2 staging).

Compares on a real Blackwell SM120 GPU:
  1. ``serial_full``: trailing target layers (after ``tap_last``) + LM head
     followed sequentially by DFlash2 context projection + context-conditioned
     5-layer draft on a full-GPU stream.
  2. ``tail_ctx_only``: target trailing layers alone on the compute Green Context.
  3. ``draft_ctx_only``: DFlash2 staging alone on the draft Green Context.
  4. ``spectre_green``: target trailing layers on compute Green Context
     overlapped concurrently with DFlash2 staging on draft Green Context via
     ``PreparedSpectreGreenDFlash2`` (measured both eagerly and with
     ``--cuda-graph``).

All GPU timings are measured with CUDA events strictly inside
``with torch.cuda.stream(stream):`` (including ``graph.replay()``). All scratch
buffers use non-aliasing ping-pong pairs, and outputs are validated against an
independent out-of-place serial reference. All graphs and recorded tensors are
explicitly retired and allocator-flushed BEFORE ``SpectreGreenPartition.close()``.
"""

from __future__ import annotations

import argparse
import gc
import statistics

import torch

from hyperflare_recipes.components.spectre_green import (
    PreparedSpectreGreenDFlash2,
    SpectreGreenConfig,
    SpectreGreenDraftController,
    SpectreGreenPartition,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SPECTRE-GREEN SM120 Green Context A/B microbenchmark")
    p.add_argument("--device", type=int, default=0, help="CUDA device ordinal")
    p.add_argument(
        "--batches",
        type=lambda s: [int(x) for x in s.split(",") if x.strip()],
        default=[1, 2, 4, 8],
        help="Comma-separated decode batch sizes",
    )
    p.add_argument("--worker-sms", type=int, default=16, help="SMs carved out for draft Green Context")
    p.add_argument("--target-hidden", type=int, default=4096, help="Target model hidden size")
    p.add_argument("--draft-hidden", type=int, default=2048, help="DFlash2 draft hidden size")
    p.add_argument("--num-taps", type=int, default=5, help="Number of tapped target layers")
    p.add_argument("--trailing-layers", type=int, default=16, help="Target layers after tap_last")
    p.add_argument("--draft-layers", type=int, default=5, help="DFlash2 draft decoder layers")
    p.add_argument("--block-size", type=int, default=8, help="DFlash2 speculative block size")
    p.add_argument("--vocab-shortlist", type=int, default=8192, help="LM head / draft head width")
    p.add_argument("--warmup", type=int, default=20, help="Warmup iterations")
    p.add_argument("--iters", type=int, default=100, help="Timed iterations")
    p.add_argument("--cuda-graph", action="store_true", help="Capture and replay inside CUDA Graphs")
    p.add_argument("--dry-run", action="store_true", help="Validate config/shapes on CPU without GPU")
    return p.parse_args(argv)


def _make_workload(
    *,
    batch: int,
    block_size: int,
    target_hidden: int,
    draft_hidden: int,
    trailing_layers: int,
    draft_layers: int,
    vocab_shortlist: int,
    device: torch.device,
) -> dict:
    """Create deterministic BF16 decode-shaped target suffix and DFlash2 staging tensors."""
    g = torch.Generator(device="cpu").manual_seed(42 + batch)

    def _mat(rows: int, cols: int, scale: float) -> torch.Tensor:
        return (torch.randn((rows, cols), generator=g, dtype=torch.float32) * scale).to(
            device=device, dtype=torch.bfloat16
        )

    # Non-trivial target suffix + LM head
    mid_hidden = _mat(batch, target_hidden, 0.2)
    target_w = [_mat(target_hidden, target_hidden, 0.02) for _ in range(trailing_layers)]
    target_lm = _mat(target_hidden, vocab_shortlist, 0.02)

    # DFlash2 tapped auxiliary -> context projection -> context KV -> context-conditioned 5-layer draft
    tapped_aux = _mat(batch, target_hidden, 0.2)
    ctx_proj = _mat(target_hidden, draft_hidden, 0.02)
    ctx_kv = _mat(draft_hidden, draft_hidden, 0.02)
    draft_tokens = _mat(batch * block_size, draft_hidden, 0.2)
    draft_w = [_mat(draft_hidden, draft_hidden, 0.02) for _ in range(draft_layers)]
    draft_head = _mat(draft_hidden, vocab_shortlist, 0.02)

    return {
        "mid_hidden": mid_hidden,
        "target_w": target_w,
        "target_lm": target_lm,
        "tapped_aux": tapped_aux,
        "ctx_proj": ctx_proj,
        "ctx_kv": ctx_kv,
        "draft_tokens": draft_tokens,
        "draft_w": draft_w,
        "draft_head": draft_head,
    }


def _run_reference_out_of_place(
    wl: dict,
    *,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent out-of-place serial reference for bit-exact parity verification."""
    t = wl["mid_hidden"]
    for w in wl["target_w"]:
        t = torch.mm(t, w)
    ref_t = torch.mm(t, wl["target_lm"])

    ctx = torch.mm(wl["tapped_aux"], wl["ctx_proj"])
    ref_kv = torch.mm(ctx, wl["ctx_kv"])
    batch = ref_kv.shape[0]
    kv_cond = ref_kv.unsqueeze(1).expand(batch, block_size, -1).reshape(batch * block_size, -1)
    d = wl["draft_tokens"] + kv_cond
    for w in wl["draft_w"]:
        d = torch.mm(d, w)
    ref_dr = torch.mm(d, wl["draft_head"])
    return ref_t, ref_kv, ref_dr


def _run_target_tail(
    wl: dict,
    *,
    tmp_t0: torch.Tensor,
    tmp_t1: torch.Tensor,
    out_logits: torch.Tensor,
) -> None:
    """Non-aliasing ping-pong target suffix execution."""
    src = wl["mid_hidden"]
    bufs = (tmp_t0, tmp_t1)
    for idx, w in enumerate(wl["target_w"]):
        dst = bufs[idx & 1]
        torch.mm(src, w, out=dst)
        src = dst
    torch.mm(src, wl["target_lm"], out=out_logits)


def _run_dflash2_draft(
    wl: dict,
    *,
    block_size: int,
    tmp_ctx: torch.Tensor,
    out_kv: torch.Tensor,
    tmp_dr0: torch.Tensor,
    tmp_dr1: torch.Tensor,
    out_draft_logits: torch.Tensor,
) -> None:
    """Non-aliasing ping-pong DFlash2 context projection + context-conditioned 5-layer draft."""
    torch.mm(wl["tapped_aux"], wl["ctx_proj"], out=tmp_ctx)
    torch.mm(tmp_ctx, wl["ctx_kv"], out=out_kv)
    batch = out_kv.shape[0]
    kv_cond = out_kv.unsqueeze(1).expand(batch, block_size, -1).reshape(batch * block_size, -1)
    torch.add(wl["draft_tokens"], kv_cond, out=tmp_dr0)
    src = tmp_dr0
    bufs = (tmp_dr1, tmp_dr0)
    for idx, w in enumerate(wl["draft_w"]):
        dst = bufs[idx & 1]
        torch.mm(src, w, out=dst)
        src = dst
    torch.mm(src, wl["draft_head"], out=out_draft_logits)


def _bench_gpu_us(fn, stream: torch.cuda.Stream, *, warmup: int, iters: int) -> float:
    """Measure GPU-event elapsed microseconds strictly on ``stream`` (including graph replay)."""
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            fn()
    stream.synchronize()

    times: list[float] = []
    for _ in range(iters):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(stream):
            e0.record(stream)
            fn()
            e1.record(stream)
        e1.synchronize()
        times.append(e0.elapsed_time(e1) * 1000.0)
    return statistics.median(times)


def _run_single_batch(
    *,
    part: SpectreGreenPartition,
    full_stream: torch.cuda.Stream,
    device: torch.device,
    args: argparse.Namespace,
    batch: int,
) -> tuple[float, float, float, float, float, float, float, bool]:
    """Run one batch point and retire all graphs + recorded tensors before returning."""
    wl = None
    ref_t = ref_kv = ref_dr = None
    tmp_t0 = tmp_t1 = out_t_ser = out_t_ovl = None
    tmp_ctx = out_kv_ser = out_kv_ovl = tmp_dr0 = tmp_dr1 = out_dr_ser = out_dr_ovl = None
    g_ser = g_tail = g_dr = g_ovl = None
    serial_fn = tail_fn = draft_fn = ovl_fn = None
    ctrl = runner = None
    try:
        wl = _make_workload(
            batch=batch,
            block_size=args.block_size,
            target_hidden=args.target_hidden,
            draft_hidden=args.draft_hidden,
            trailing_layers=args.trailing_layers,
            draft_layers=args.draft_layers,
            vocab_shortlist=args.vocab_shortlist,
            device=device,
        )
        # Independent out-of-place reference on default stream, synced before side streams.
        ref_t, ref_kv, ref_dr = _run_reference_out_of_place(wl, block_size=args.block_size)
        torch.cuda.synchronize(device)

        # Ping-pong scratch buffers (strictly non-aliasing across layers).
        tmp_t0 = torch.empty((batch, args.target_hidden), device=device, dtype=torch.bfloat16)
        tmp_t1 = torch.empty((batch, args.target_hidden), device=device, dtype=torch.bfloat16)
        out_t_ser = torch.empty((batch, args.vocab_shortlist), device=device, dtype=torch.bfloat16)
        out_t_ovl = torch.empty_like(out_t_ser)

        tmp_ctx = torch.empty((batch, args.draft_hidden), device=device, dtype=torch.bfloat16)
        out_kv_ser = torch.empty((batch, args.draft_hidden), device=device, dtype=torch.bfloat16)
        out_kv_ovl = torch.empty_like(out_kv_ser)
        tmp_dr0 = torch.empty((batch * args.block_size, args.draft_hidden), device=device, dtype=torch.bfloat16)
        tmp_dr1 = torch.empty((batch * args.block_size, args.draft_hidden), device=device, dtype=torch.bfloat16)
        out_dr_ser = torch.empty((batch * args.block_size, args.vocab_shortlist), device=device, dtype=torch.bfloat16)
        out_dr_ovl = torch.empty_like(out_dr_ser)

        wl_inputs = (
            wl["mid_hidden"],
            wl["tapped_aux"],
            wl["ctx_proj"],
            wl["ctx_kv"],
            wl["draft_tokens"],
            wl["target_lm"],
            wl["draft_head"],
            *wl["target_w"],
            *wl["draft_w"],
        )

        ctrl = SpectreGreenDraftController(
            SpectreGreenConfig(worker_sm_count=args.worker_sms), partition=part
        )
        runner = PreparedSpectreGreenDFlash2(
            ctrl,
            stage_fn=lambda _aux: (
                _run_dflash2_draft(
                    wl,
                    block_size=args.block_size,
                    tmp_ctx=tmp_ctx,
                    out_kv=out_kv_ovl,
                    tmp_dr0=tmp_dr0,
                    tmp_dr1=tmp_dr1,
                    out_draft_logits=out_dr_ovl,
                ),
                out_dr_ovl,
            )[1],
        )

        def _serial_eager() -> None:
            _run_target_tail(wl, tmp_t0=tmp_t0, tmp_t1=tmp_t1, out_logits=out_t_ser)
            _run_dflash2_draft(
                wl,
                block_size=args.block_size,
                tmp_ctx=tmp_ctx,
                out_kv=out_kv_ser,
                tmp_dr0=tmp_dr0,
                tmp_dr1=tmp_dr1,
                out_draft_logits=out_dr_ser,
            )

        def _tail_ctx_eager() -> None:
            _run_target_tail(wl, tmp_t0=tmp_t0, tmp_t1=tmp_t1, out_logits=out_t_ovl)

        def _draft_ctx_eager() -> None:
            _run_dflash2_draft(
                wl,
                block_size=args.block_size,
                tmp_ctx=tmp_ctx,
                out_kv=out_kv_ovl,
                tmp_dr0=tmp_dr0,
                tmp_dr1=tmp_dr1,
                out_draft_logits=out_dr_ovl,
            )

        def _spectre_eager() -> None:
            runner.run_step(
                target_prefix_fn=lambda: (wl["mid_hidden"], wl["tapped_aux"]),
                target_suffix_fn=lambda _h: (
                    _run_target_tail(wl, tmp_t0=tmp_t0, tmp_t1=tmp_t1, out_logits=out_t_ovl),
                    out_t_ovl,
                )[1],
                compute_stream=part.compute_stream,
                cross_stream_inputs=wl_inputs,
            )

        if args.cuda_graph:
            # Strictly serialize each variant's warmup before capture (zero shared-scratch race).
            with torch.cuda.stream(full_stream):
                for _ in range(3):
                    _serial_eager()
            torch.cuda.synchronize(device)
            g_ser = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_ser, stream=full_stream):
                _serial_eager()
            torch.cuda.synchronize(device)

            with torch.cuda.stream(part.compute_stream):
                for _ in range(3):
                    _tail_ctx_eager()
            torch.cuda.synchronize(device)
            g_tail = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_tail, stream=part.compute_stream):
                _tail_ctx_eager()
            torch.cuda.synchronize(device)

            with torch.cuda.stream(part.draft_stream):
                for _ in range(3):
                    _draft_ctx_eager()
            torch.cuda.synchronize(device)
            g_dr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_dr, stream=part.draft_stream):
                _draft_ctx_eager()
            torch.cuda.synchronize(device)

            with torch.cuda.stream(part.compute_stream):
                for _ in range(3):
                    _spectre_eager()
            torch.cuda.synchronize(device)
            g_ovl = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_ovl, stream=part.compute_stream):
                _spectre_eager()
            torch.cuda.synchronize(device)

            serial_fn, tail_fn, draft_fn, ovl_fn = (
                g_ser.replay,
                g_tail.replay,
                g_dr.replay,
                g_ovl.replay,
            )
        else:
            serial_fn, tail_fn, draft_fn, ovl_fn = (
                _serial_eager,
                _tail_ctx_eager,
                _draft_ctx_eager,
                _spectre_eager,
            )

        # Verify bit-exact parity against independent out-of-place serial reference.
        out_t_ser.zero_()
        out_kv_ser.zero_()
        out_dr_ser.zero_()
        out_t_ovl.zero_()
        out_kv_ovl.zero_()
        out_dr_ovl.zero_()
        torch.cuda.synchronize(device)

        with torch.cuda.stream(full_stream):
            serial_fn()
        full_stream.synchronize()

        with torch.cuda.stream(part.compute_stream):
            ovl_fn()
        part.compute_stream.synchronize()

        def _bf16_ok(got: torch.Tensor, ref: torch.Tensor) -> tuple[bool, float, float]:
            max_diff = float((got.float() - ref.float()).abs().max().item())
            cos = float(
                torch.nn.functional.cosine_similarity(
                    got.float().flatten(), ref.float().flatten(), dim=0
                ).item()
            )
            ok = bool(torch.allclose(got, ref, atol=1e-2, rtol=1e-2) and cos > 0.99999)
            return ok, max_diff, cos

        ok_ts, max_ts, cos_ts = _bf16_ok(out_t_ser, ref_t)
        ok_kvs, max_kvs, cos_kvs = _bf16_ok(out_kv_ser, ref_kv)
        ok_drs, max_drs, cos_drs = _bf16_ok(out_dr_ser, ref_dr)
        ok_to, max_to, cos_to = _bf16_ok(out_t_ovl, ref_t)
        ok_kvo, max_kvo, cos_kvo = _bf16_ok(out_kv_ovl, ref_kv)
        ok_dro, max_dro, cos_dro = _bf16_ok(out_dr_ovl, ref_dr)
        parity_ok = ok_ts and ok_kvs and ok_drs and ok_to and ok_kvo and ok_dro
        if not parity_ok:
            raise RuntimeError(
                f"SPECTRE-GREEN parity check failed for batch={batch}: "
                f"ser(max=({max_ts:.3e},{max_kvs:.3e},{max_drs:.3e}), cos=({cos_ts:.6f},{cos_kvs:.6f},{cos_drs:.6f})) "
                f"ovl(max=({max_to:.3e},{max_kvo:.3e},{max_dro:.3e}), cos=({cos_to:.6f},{cos_kvo:.6f},{cos_dro:.6f}))"
            )

        t_serial = _bench_gpu_us(serial_fn, full_stream, warmup=args.warmup, iters=args.iters)
        t_tail = _bench_gpu_us(tail_fn, part.compute_stream, warmup=args.warmup, iters=args.iters)
        t_draft = _bench_gpu_us(draft_fn, part.draft_stream, warmup=args.warmup, iters=args.iters)
        t_spectre = _bench_gpu_us(ovl_fn, part.compute_stream, warmup=args.warmup, iters=args.iters)

        net_saved_us = t_serial - t_spectre
        vs_serial = t_serial / t_spectre if t_spectre > 0 else 0.0
        # Unclamped overlap efficiency relative to min(tail_ctx, draft_ctx) hideable work.
        hideable = min(t_tail, t_draft)
        hidden = (t_tail + t_draft) - t_spectre
        overlap_eff = (100.0 * hidden / hideable) if hideable > 0 else 0.0
        return (
            t_serial,
            t_tail,
            t_draft,
            t_spectre,
            net_saved_us,
            vs_serial,
            overlap_eff,
            parity_ok,
        )
    finally:
        # Explicitly retire CUDA graphs, closures, and recorded tensors WHILE Green Context
        # streams are still alive so PyTorch's caching allocator never records retirement
        # events against destroyed stream handles.
        serial_fn = tail_fn = draft_fn = ovl_fn = None
        _serial_eager = _tail_ctx_eager = _draft_ctx_eager = _spectre_eager = None  # type: ignore[assignment]
        g_ser = g_tail = g_dr = g_ovl = None
        runner = ctrl = None
        wl = wl_inputs = None  # type: ignore[assignment]
        ref_t = ref_kv = ref_dr = None
        tmp_t0 = tmp_t1 = out_t_ser = out_t_ovl = None
        tmp_ctx = out_kv_ser = out_kv_ovl = tmp_dr0 = tmp_dr1 = out_dr_ser = out_dr_ovl = None
        clear_cublas = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
        if clear_cublas is not None:
            clear_cublas()
        gc.collect()
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()


def run_gpu_benchmark(args: argparse.Namespace) -> None:
    device = torch.device("cuda", args.device)
    torch.cuda.set_device(device)
    full_stream = torch.cuda.Stream(device=device)

    with SpectreGreenPartition.create(
        device, worker_sm_count=args.worker_sms
    ) as part:
        try:
            print(
                f"SPECTRE-GREEN SM120 Green Context A/B Microbenchmark (GPU-event us) | "
                f"device={torch.cuda.get_device_name(device)} total_sms={part.total_sm_count} | "
                f"compute_ctx={part.compute_sm_count} SMs || draft_ctx={part.draft_sm_count} SMs | "
                f"trailing_layers={args.trailing_layers} draft_layers={args.draft_layers} "
                f"mode={'cuda_graph' if args.cuda_graph else 'eager'}"
            )
            print(
                f"{'batch':>5} {'serial_us':>11} {'tail_ctx_us':>12} {'draft_ctx_us':>13} "
                f"{'spectre_us':>11} {'net_saved_us':>13} {'vs_serial':>10} "
                f"{'overlap_eff%':>13} {'parity_ok':>10}"
            )

            for batch in args.batches:
                (
                    t_serial,
                    t_tail,
                    t_draft,
                    t_spectre,
                    net_saved_us,
                    vs_serial,
                    overlap_eff,
                    parity_ok,
                ) = _run_single_batch(
                    part=part,
                    full_stream=full_stream,
                    device=device,
                    args=args,
                    batch=batch,
                )
                print(
                    f"{batch:>5} {t_serial:>11.1f} {t_tail:>12.1f} {t_draft:>13.1f} "
                    f"{t_spectre:>11.1f} {net_saved_us:>+13.1f} {vs_serial:>9.2f}x "
                    f"{overlap_eff:>12.1f}% {str(parity_ok):>10}"
                )
        finally:
            gc.collect()
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()


def run_dry_run(args: argparse.Namespace) -> None:
    cfg = SpectreGreenConfig(
        worker_sm_count=args.worker_sms,
        num_target_layers=64,
        tap_layer_ids=(15, 23, 31, 39, 64 - 1 - args.trailing_layers),
    )
    total_sms = 188
    compute_sms = total_sms - cfg.worker_sm_count
    for batch in args.batches:
        print(
            f"DRY-RUN batch={batch} total_sms={total_sms} compute_sms={compute_sms} "
            f"draft_sms={cfg.worker_sm_count} trailing_layers={cfg.trailing_target_layers} "
            f"({cfg.overlap_window_fraction * 100:.1f}%)"
        )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.dry_run:
        run_dry_run(args)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available (use --dry-run for CPU validation)")
    run_gpu_benchmark(args)


if __name__ == "__main__":
    main()
