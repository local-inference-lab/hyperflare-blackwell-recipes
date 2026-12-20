# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared ctypes bindings for Muse-Glimmer & DFlash-2 zero-spill SM120a/SM121a kernels.

All 21 kernels (19 exported C-ABI launch_* symbols) target SM120a/SM121a without
runtime environment-variable toggles. EXL3 paths support 3.0 / 3.5 / 4.0 / 5.0 /
6.0 bpw MUL1 checkpoints and operate strictly on FP16/BF16/FP8 activations,
Hadamard sign vectors, centered RMSNorm weights, and unit-scale FP8 E4M3 KV
caches. Compilation occurs once before CUDA graph capture.
"""

from __future__ import annotations

import ctypes
from functools import cache
import hashlib
import math
from pathlib import Path
import shutil
import subprocess
import tempfile

import torch

_CSRC_DIR = Path(__file__).parent / "csrc" / "muse_glimmer"
_KERNEL_FILES = (
    "muse_gqa16_tc_fp8_gate.cu",
    "exl3_mlp_megakernel.cu",
    "exl3_oproj_sandwich_mlp.cu",
    "exl3_trellis_post_had128_epilogue.cu",
    "exl3_trellis_gemv_had128.cu",
    "dflash2_dyn_conv2_res_norm.cu",
    "dflash2_selector_chain15.cu",
    "dflash2_head_shortlist_v4.cu",
    "exl3_trellis_r5_roofline.cu",
    "dflash2_nvfp4_b16_gemm.cu",
    "exl3_trellis_batched_tc.cu",
    "muse_gqa16_prefill_tc_fp8.cu",
    "exl3_down_sandwich_qkvg.cu",
    "exl3_sigmoid_gate_pre_had128.cu",
    "muse_head_norm_rope.cu",
    "exl3_kv_pair_sm120.cu",
    "muse_glimmer_ops.cu",
)
_EXL3_HALF_BITS = (6, 7, 8, 10, 12)
_SUPPORTED_ARCHES = {(12, 0): "sm_120a", (12, 1): "sm_121a"}
_MAX_OPROJ_SMEM_BYTES = 48 * 1024
_LOADED_LIBS: dict[tuple[str, str], ctypes.CDLL] = {}
_DEFAULT_KERNEL_CACHE: str | None = None


@cache
def _source_digest() -> str:
    digest = hashlib.sha256()
    for name in _KERNEL_FILES:
        digest.update(name.encode())
        digest.update((_CSRC_DIR / name).read_bytes())
    return digest.hexdigest()


def _arch_flag(device: torch.device) -> str:
    if device.type != "cuda":
        raise ValueError(f"Muse-Glimmer fused CUDA kernels require a CUDA device, got {device}")
    major, minor = torch.cuda.get_device_capability(device)
    arch = _SUPPORTED_ARCHES.get((major, minor))
    if arch is None:
        raise ValueError(
            f"Muse-Glimmer fused CUDA kernels target SM120a/SM121a only; got SM{major}{minor}"
        )
    return arch


@cache
def _compile_cached(cache_root: str, arch: str, digest: str) -> str:
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "Muse-Glimmer fused CUDA kernels must be compiled before CUDA graph capture"
        )
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        raise RuntimeError("nvcc is required to build libmuse_glimmer_kernels.so")
    build_dir = Path(cache_root) / "muse-glimmer-kernels" / f"{arch}-{digest[:16]}"
    build_dir.mkdir(parents=True, exist_ok=True)
    so_path = build_dir / "libmuse_glimmer_kernels.so"
    if not so_path.is_file():
        tmp_path = build_dir / "libmuse_glimmer_kernels.so.tmp"
        extra_includes: list[str] = []
        nvcc_inc = Path(nvcc).resolve().parent.parent / "include"
        if (nvcc_inc / "cccl").is_dir():
            extra_includes.extend(["-I", str(nvcc_inc / "cccl")])
        if not ((nvcc_inc / "nv" / "target").is_file() or (nvcc_inc / "cccl" / "nv" / "target").is_file()):
            try:
                import flashinfer

                fi_cccl = Path(flashinfer.__file__).resolve().parent / "data" / "cccl" / "libcudacxx" / "include"
                if (fi_cccl / "nv" / "target").is_file():
                    extra_includes.extend(["-I", str(fi_cccl)])
            except Exception:
                pass
        host_cc = shutil.which("g++-15") or shutil.which("g++-14")
        ccbin_args = ["-ccbin", host_cc] if host_cc is not None else ["-allow-unsupported-compiler"]
        cmd = [
            nvcc,
            "-O3",
            "--shared",
            *ccbin_args,
            "-Xcompiler",
            "-fPIC",
            f"-gencode=arch=compute_{arch[3:]},code={arch}",
            *extra_includes,
            "-I",
            str(_CSRC_DIR),
            str(_CSRC_DIR / "muse_glimmer_ops.cu"),
            "-o",
            str(tmp_path),
        ]
        subprocess.run(cmd, check=True)
        tmp_path.replace(so_path)
    return str(so_path)


def _configure_signatures(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.mg_choose_gqa16_splits.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.mg_choose_gqa16_splits.restype = ctypes.c_int

    lib.launch_muse_gqa16_tc_fp8_gate.argtypes = [
        ctypes.c_void_p,  # q_raw
        ctypes.c_void_p,  # k_cache
        ctypes.c_void_p,  # v_cache
        ctypes.c_void_p,  # gate
        ctypes.c_void_p,  # part_o
        ctypes.c_void_p,  # part_m
        ctypes.c_void_p,  # part_l
        ctypes.c_void_p,  # out
        ctypes.c_int,     # B
        ctypes.c_int,     # HKV
        ctypes.c_int,     # S
        ctypes.c_int,     # num_splits
        ctypes.c_float,   # sm_scale
        ctypes.c_void_p,  # stream
    ]
    lib.launch_muse_gqa16_tc_fp8_gate.restype = ctypes.c_int

    lib.launch_exl3_post_swiglu_pre_had128.argtypes = [
        ctypes.c_void_p,  # gate_raw
        ctypes.c_void_p,  # up_raw
        ctypes.c_void_p,  # svh_gate
        ctypes.c_void_p,  # svh_up
        ctypes.c_void_p,  # suh_down
        ctypes.c_void_p,  # down_in
        ctypes.c_int,     # M
        ctypes.c_int,     # N
        ctypes.c_void_p,  # stream
    ]
    lib.launch_exl3_post_swiglu_pre_had128.restype = ctypes.c_int

    lib.launch_exl3_oproj_sandwich_mlp.argtypes = [
        ctypes.c_void_p,  # o_raw
        ctypes.c_void_p,  # svh_o
        ctypes.c_void_p,  # w_post_attn
        ctypes.c_void_p,  # residual
        ctypes.c_void_p,  # w_pre_ffn
        ctypes.c_void_p,  # suh_gate
        ctypes.c_void_p,  # suh_up
        ctypes.c_void_p,  # gate_in
        ctypes.c_void_p,  # up_in
        ctypes.c_int,     # M
        ctypes.c_int,     # H
        ctypes.c_void_p,  # stream
    ]
    lib.launch_exl3_oproj_sandwich_mlp.restype = ctypes.c_int

    lib.launch_exl3_trellis_post_had128_epilogue.argtypes = [
        ctypes.c_void_p,  # gemm_out
        ctypes.c_void_p,  # svh
        ctypes.c_void_p,  # residual (nullable)
        ctypes.c_void_p,  # out_bf16
        ctypes.c_int,     # M
        ctypes.c_int,     # N
        ctypes.c_void_p,  # stream
    ]
    lib.launch_exl3_trellis_post_had128_epilogue.restype = ctypes.c_int

    lib.launch_exl3_trellis_gemv_had128.argtypes = [
        ctypes.c_void_p,  # x_rot
        ctypes.c_void_p,  # trellis
        ctypes.c_void_p,  # svh
        ctypes.c_void_p,  # out_bf16
        ctypes.c_int,     # M
        ctypes.c_int,     # K
        ctypes.c_int,     # N
        ctypes.c_int,     # half_bits
        ctypes.c_void_p,  # stream
    ]
    lib.launch_exl3_trellis_gemv_had128.restype = ctypes.c_int

    lib.launch_dflash2_dyn_conv2_res_norm.argtypes = [
        ctypes.c_void_p,  # X
        ctypes.c_void_p,  # Delta
        ctypes.c_void_p,  # Base
        ctypes.c_void_p,  # Residual
        ctypes.c_void_p,  # Weight
        ctypes.c_void_p,  # OutResidual
        ctypes.c_void_p,  # OutNorm
        ctypes.c_int,     # B
        ctypes.c_int,     # H
        ctypes.c_float,   # eps
        ctypes.c_void_p,  # stream
    ]
    lib.launch_dflash2_dyn_conv2_res_norm.restype = ctypes.c_int

    lib.launch_dflash2_selector_chain15.argtypes = [
        ctypes.c_void_p,  # pred_cb
        ctypes.c_void_p,  # succ_cb
        ctypes.c_void_p,  # feat
        ctypes.c_void_p,  # unary
        ctypes.c_void_p,  # ids
        ctypes.c_void_p,  # init_pred
        ctypes.c_void_p,  # out_scores
        ctypes.c_void_p,  # out_toks
        ctypes.c_int,     # B
        ctypes.c_void_p,  # stream
    ]
    lib.launch_dflash2_selector_chain15.restype = ctypes.c_int

    lib.launch_dflash2_head_shortlist_v4.argtypes = [
        ctypes.c_void_p,  # logits
        ctypes.c_void_p,  # part_v
        ctypes.c_void_p,  # part_i
        ctypes.c_void_p,  # out_v
        ctypes.c_void_p,  # out_i
        ctypes.c_int,     # B
        ctypes.c_int,     # V
        ctypes.c_int,     # S
        ctypes.c_float,   # ratio
        ctypes.c_float,   # cap
        ctypes.c_void_p,  # stream
    ]
    lib.launch_dflash2_head_shortlist_v4.restype = ctypes.c_int

    lib.launch_exl3_trellis_gemv_k4_splitk.argtypes = [
        ctypes.c_void_p,  # x_rot
        ctypes.c_void_p,  # trellis
        ctypes.c_void_p,  # svh
        ctypes.c_void_p,  # residual (nullable)
        ctypes.c_void_p,  # c_tmp
        ctypes.c_void_p,  # out_bf16
        ctypes.c_int,     # M
        ctypes.c_int,     # K
        ctypes.c_int,     # N
        ctypes.c_int,     # split_k
        ctypes.c_void_p,  # stream
    ]
    lib.launch_exl3_trellis_gemv_k4_splitk.restype = ctypes.c_int

    lib.launch_exl3_trellis_gemv_k6_lmhead_quad_argmax.argtypes = [
        ctypes.c_void_p,  # x_rot
        ctypes.c_void_p,  # trellis
        ctypes.c_void_p,  # svh
        ctypes.c_void_p,  # out_bf16 (nullable)
        ctypes.c_void_p,  # blk_max_v (nullable)
        ctypes.c_void_p,  # blk_max_i (nullable)
        ctypes.c_int,     # M
        ctypes.c_int,     # K
        ctypes.c_int,     # N
        ctypes.c_void_p,  # stream
    ]
    lib.launch_exl3_trellis_gemv_k6_lmhead_quad_argmax.restype = ctypes.c_int

    lib.launch_dflash2_nvfp4_b16_linear.argtypes = [
        ctypes.c_void_p,  # x
        ctypes.c_void_p,  # w_packed
        ctypes.c_void_p,  # w_scale
        ctypes.c_void_p,  # residual (nullable)
        ctypes.c_void_p,  # c_tmp
        ctypes.c_void_p,  # out
        ctypes.c_int,     # M
        ctypes.c_int,     # K
        ctypes.c_int,     # N
        ctypes.c_int,     # split_k
        ctypes.c_float,   # scale2
        ctypes.c_void_p,  # stream
    ]
    lib.launch_dflash2_nvfp4_b16_linear.restype = ctypes.c_int

    lib.launch_dflash2_nvfp4_b16_swiglu.argtypes = [
        ctypes.c_void_p,  # x
        ctypes.c_void_p,  # gate_packed
        ctypes.c_void_p,  # gate_scale
        ctypes.c_void_p,  # up_packed
        ctypes.c_void_p,  # up_scale
        ctypes.c_void_p,  # out
        ctypes.c_int,     # M
        ctypes.c_int,     # K
        ctypes.c_int,     # N
        ctypes.c_float,   # gate_scale2
        ctypes.c_float,   # up_scale2
        ctypes.c_void_p,  # stream
    ]
    lib.launch_dflash2_nvfp4_b16_swiglu.restype = ctypes.c_int

    lib.launch_exl3_trellis_batched_tc.argtypes = [
        ctypes.c_void_p,  # x_rot
        ctypes.c_void_p,  # trellis
        ctypes.c_void_p,  # svh
        ctypes.c_void_p,  # residual (nullable)
        ctypes.c_void_p,  # c_tmp (nullable when split_k == 1)
        ctypes.c_void_p,  # out_bf16
        ctypes.c_int,     # M
        ctypes.c_int,     # K
        ctypes.c_int,     # N
        ctypes.c_int,     # half_bits
        ctypes.c_int,     # split_k
        ctypes.c_void_p,  # stream
    ]
    lib.launch_exl3_trellis_batched_tc.restype = ctypes.c_int

    lib.launch_muse_gqa16_prefill_tc_fp8_swa.argtypes = [
        ctypes.c_void_p,  # q_raw
        ctypes.c_void_p,  # k_cache
        ctypes.c_void_p,  # v_cache
        ctypes.c_void_p,  # gate (nullable)
        ctypes.c_void_p,  # out
        ctypes.c_int,     # B
        ctypes.c_int,     # HKV
        ctypes.c_int,     # S_q
        ctypes.c_int,     # S_k
        ctypes.c_int,     # window
        ctypes.c_int,     # q_offset
        ctypes.c_int,     # apply_qnorm
        ctypes.c_float,   # sm_scale
        ctypes.c_void_p,  # stream
    ]
    lib.launch_muse_gqa16_prefill_tc_fp8_swa.restype = ctypes.c_int

    lib.launch_exl3_down_sandwich_qkvg.argtypes = [
        ctypes.c_void_p,  # down_raw (nullable)
        ctypes.c_void_p,  # svh_down (nullable)
        ctypes.c_void_p,  # w_post_ffn (nullable)
        ctypes.c_void_p,  # residual (in/out)
        ctypes.c_void_p,  # w_next_in (nullable)
        ctypes.c_void_p,  # suh_q (nullable)
        ctypes.c_void_p,  # suh_k (nullable)
        ctypes.c_void_p,  # suh_v (nullable)
        ctypes.c_void_p,  # suh_g (nullable)
        ctypes.c_void_p,  # q_in (nullable)
        ctypes.c_void_p,  # k_in (nullable)
        ctypes.c_void_p,  # v_in (nullable)
        ctypes.c_void_p,  # g_in (nullable)
        ctypes.c_int,     # M
        ctypes.c_int,     # H
        ctypes.c_float,   # eps_post
        ctypes.c_float,   # eps_pre
        ctypes.c_void_p,  # stream
    ]
    lib.launch_exl3_down_sandwich_qkvg.restype = ctypes.c_int

    lib.launch_exl3_sigmoid_gate_pre_had128.argtypes = [
        ctypes.c_void_p,  # attended
        ctypes.c_void_p,  # gate
        ctypes.c_void_p,  # suh_o
        ctypes.c_void_p,  # o_in
        ctypes.c_int,     # M
        ctypes.c_int,     # D
        ctypes.c_void_p,  # stream
    ]
    lib.launch_exl3_sigmoid_gate_pre_had128.restype = ctypes.c_int

    lib.launch_muse_head_norm_rope_qk.argtypes = [
        ctypes.c_void_p,   # q_in
        ctypes.c_void_p,   # k_in
        ctypes.c_void_p,   # positions (nullable)
        ctypes.c_void_p,   # inv_freq (nullable)
        ctypes.c_void_p,   # q_out
        ctypes.c_void_p,   # k_out
        ctypes.c_int,      # tokens
        ctypes.c_int,      # n_q
        ctypes.c_int,      # n_k
        ctypes.c_int,      # rotary_dim
        ctypes.c_float,    # eps
        ctypes.c_float,    # q_scale
        ctypes.c_int64,    # q_tok_stride
        ctypes.c_int64,    # k_tok_stride
        ctypes.c_void_p,   # stream
    ]
    lib.launch_muse_head_norm_rope_qk.restype = ctypes.c_int

    lib.launch_exl3_kv_pair_k4_1launch_had128.argtypes = [
        ctypes.c_void_p,   # x_rot_k
        ctypes.c_void_p,   # x_rot_v
        ctypes.c_void_p,   # k_trellis
        ctypes.c_void_p,   # v_trellis
        ctypes.c_void_p,   # k_svh
        ctypes.c_void_p,   # v_svh
        ctypes.c_void_p,   # c_tmp
        ctypes.c_void_p,   # done_ctr
        ctypes.c_void_p,   # k_out
        ctypes.c_void_p,   # v_out
        ctypes.c_int,      # M
        ctypes.c_int,      # K
        ctypes.c_int,      # N
        ctypes.c_int,      # split_k
        ctypes.c_void_p,   # stream
    ]
    lib.launch_exl3_kv_pair_k4_1launch_had128.restype = ctypes.c_int

    lib.launch_exl3_kv_pair_k4_2stage_had128.argtypes = [
        ctypes.c_void_p,   # x_rot_k
        ctypes.c_void_p,   # x_rot_v
        ctypes.c_void_p,   # k_trellis
        ctypes.c_void_p,   # v_trellis
        ctypes.c_void_p,   # k_svh
        ctypes.c_void_p,   # v_svh
        ctypes.c_void_p,   # c_tmp
        ctypes.c_void_p,   # k_out
        ctypes.c_void_p,   # v_out
        ctypes.c_int,      # M
        ctypes.c_int,      # K
        ctypes.c_int,      # N
        ctypes.c_int,      # split_k
        ctypes.c_void_p,   # stream
    ]
    lib.launch_exl3_kv_pair_k4_2stage_had128.restype = ctypes.c_int

    lib.launch_exl3_kv_pair_2stage_had128.argtypes = [
        ctypes.c_void_p,   # x_rot_k
        ctypes.c_void_p,   # x_rot_v
        ctypes.c_void_p,   # k_trellis
        ctypes.c_void_p,   # v_trellis
        ctypes.c_void_p,   # k_svh
        ctypes.c_void_p,   # v_svh
        ctypes.c_void_p,   # c_tmp
        ctypes.c_void_p,   # k_out
        ctypes.c_void_p,   # v_out
        ctypes.c_int,      # M
        ctypes.c_int,      # K
        ctypes.c_int,      # N
        ctypes.c_int,      # half_bits
        ctypes.c_int,      # split_k
        ctypes.c_void_p,   # stream
    ]
    lib.launch_exl3_kv_pair_2stage_had128.restype = ctypes.c_int
    return lib


def is_muse_glimmer_kernels_supported(device: torch.device | str) -> bool:
    """Return True when the device is a CUDA SM120a/SM121a GPU supported by this library."""
    dev = torch.device(device)
    if dev.type != "cuda":
        return False
    return torch.cuda.get_device_capability(dev) in _SUPPORTED_ARCHES


def prepare_muse_glimmer_kernels(
    device: torch.device | str,
    *,
    kernel_cache: Path | str | None = None,
) -> ctypes.CDLL:
    """Compile (if needed) and load the SM120a/SM121a fused kernel library once before capture."""
    global _DEFAULT_KERNEL_CACHE
    dev = torch.device(device)
    arch = _arch_flag(dev)
    if kernel_cache is not None:
        _DEFAULT_KERNEL_CACHE = str(Path(kernel_cache).resolve())
    cache_root = _DEFAULT_KERNEL_CACHE or str((Path(tempfile.gettempdir()) / "flare-muse-glimmer-kernels").resolve())
    digest = _source_digest()
    so_path = _compile_cached(cache_root, arch, digest)
    key = (so_path, arch)
    lib = _LOADED_LIBS.get(key)
    if lib is None:
        lib = _configure_signatures(ctypes.CDLL(so_path))
        _LOADED_LIBS[key] = lib
    return lib


def _stream_ptr(device: torch.device) -> int:
    return int(torch.cuda.current_stream(device).cuda_stream)


def choose_gqa16_splits(batch: int, kv_heads: int, seq_len: int, max_splits: int = 192) -> int:
    """Select split-KV partition count aligned to 4 warps/CTA for Muse-Glimmer GQA-16:1."""
    if batch <= 0 or kv_heads <= 0 or seq_len <= 0 or max_splits <= 0:
        raise ValueError(
            f"invalid GQA-16 split geometry: B={batch}, HKV={kv_heads}, S={seq_len}, max_splits={max_splits}"
        )
    target_warps = 384 if seq_len >= 8192 else 192
    splits = (target_warps + batch * kv_heads - 1) // (batch * kv_heads)
    splits = ((splits + 3) // 4) * 4
    if splits > max_splits:
        splits = (max_splits // 4) * 4
    if splits < 4:
        splits = 4
    if seq_len // splits < 32:
        splits = max(4, ((seq_len // 32) // 4) * 4)
    return splits


def fused_gqa16_tc_fp8_decode_gate(
    q_raw: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    gate: torch.Tensor,
    out: torch.Tensor,
    part_o: torch.Tensor,
    part_m: torch.Tensor,
    part_l: torch.Tensor,
    *,
    sm_scale: float | None = None,
    num_splits: int | None = None,
    kernel_cache: Path | str | None = None,
) -> torch.Tensor:
    """Run zero-spill Tensor-Core m16n8k16 FP8-KV GQA-16:1 decode with inline Q-norm and gate."""
    if (
        q_raw.ndim != 3
        or gate.shape != q_raw.shape
        or out.shape != q_raw.shape
        or q_raw.shape[-1] != 128
        or q_raw.shape[1] % 16 != 0
    ):
        raise ValueError(
            f"fused_gqa16_tc_fp8_decode_gate expects [B, 16*HKV, 128] q/gate/out, got {tuple(q_raw.shape)}"
        )
    batch, q_heads, head_dim = (int(v) for v in q_raw.shape)
    kv_heads = q_heads // 16
    if (
        k_cache.ndim != 3
        or v_cache.shape != k_cache.shape
        or k_cache.shape[0] != batch * kv_heads
        or k_cache.shape[2] != head_dim
    ):
        raise ValueError(
            f"expected contiguous [B*HKV, S, 128] FP8 KV caches for B={batch}, HKV={kv_heads}, "
            f"got {tuple(k_cache.shape)}"
        )
    if (
        q_raw.dtype != torch.bfloat16
        or gate.dtype != torch.bfloat16
        or out.dtype != torch.bfloat16
        or k_cache.dtype != torch.float8_e4m3fn
        or v_cache.dtype != torch.float8_e4m3fn
    ):
        raise TypeError("fused_gqa16_tc_fp8_decode_gate requires BF16 q/gate/out and FP8 E4M3 KV caches")
    if not all(t.is_contiguous() for t in (q_raw, k_cache, v_cache, gate, out, part_o, part_m, part_l)):
        raise ValueError("fused_gqa16_tc_fp8_decode_gate requires contiguous tensors")
    seq_len = int(k_cache.shape[1])
    if seq_len <= 0:
        raise ValueError(f"fused_gqa16_tc_fp8_decode_gate requires positive seq_len, got {seq_len}")
    splits = choose_gqa16_splits(batch, kv_heads, seq_len) if num_splits is None else int(num_splits)
    needed_pm = batch * kv_heads * splits * 16
    if part_m.numel() < needed_pm or part_l.numel() < needed_pm or part_o.numel() < needed_pm * 128:
        raise ValueError("GQA-16 split-KV scratch buffers are smaller than required")
    scale = (1.0 / math.sqrt(float(head_dim))) if sm_scale is None else float(sm_scale)
    lib = prepare_muse_glimmer_kernels(q_raw.device, kernel_cache=kernel_cache)
    rc = lib.launch_muse_gqa16_tc_fp8_gate(
        q_raw.data_ptr(),
        k_cache.data_ptr(),
        v_cache.data_ptr(),
        gate.data_ptr(),
        part_o.data_ptr(),
        part_m.data_ptr(),
        part_l.data_ptr(),
        out.data_ptr(),
        batch,
        kv_heads,
        seq_len,
        splits,
        scale,
        _stream_ptr(q_raw.device),
    )
    if rc != 0:
        raise RuntimeError(f"launch_muse_gqa16_tc_fp8_gate failed with status {rc}")
    return out


def fused_exl3_post_swiglu_pre_had128(
    gate_raw: torch.Tensor,
    up_raw: torch.Tensor,
    svh_gate: torch.Tensor,
    svh_up: torch.Tensor,
    suh_down: torch.Tensor,
    down_in: torch.Tensor,
    *,
    kernel_cache: Path | str | None = None,
) -> torch.Tensor:
    """Run the fused 5-stage EXL3 MLP transition (bitrate-agnostic, odd-tail guarded)."""
    if (
        gate_raw.ndim != 2
        or up_raw.shape != gate_raw.shape
        or down_in.shape != gate_raw.shape
        or svh_gate.shape != (gate_raw.shape[1],)
        or svh_up.shape != (gate_raw.shape[1],)
        or suh_down.shape != (gate_raw.shape[1],)
    ):
        raise ValueError("fused_exl3_post_swiglu_pre_had128 requires matching [M, N] and [N] tensors")
    if not all(t.dtype == torch.float16 for t in (gate_raw, up_raw, svh_gate, svh_up, suh_down, down_in)):
        raise TypeError("fused_exl3_post_swiglu_pre_had128 requires FP16 tensors")
    if not all(t.is_contiguous() for t in (gate_raw, up_raw, svh_gate, svh_up, suh_down, down_in)):
        raise ValueError("fused_exl3_post_swiglu_pre_had128 requires contiguous tensors")
    rows, width = int(gate_raw.shape[0]), int(gate_raw.shape[1])
    if rows <= 0 or width <= 0:
        raise ValueError(f"fused_exl3_post_swiglu_pre_had128 requires positive [M, N], got ({rows}, {width})")
    lib = prepare_muse_glimmer_kernels(gate_raw.device, kernel_cache=kernel_cache)
    rc = lib.launch_exl3_post_swiglu_pre_had128(
        gate_raw.data_ptr(),
        up_raw.data_ptr(),
        svh_gate.data_ptr(),
        svh_up.data_ptr(),
        suh_down.data_ptr(),
        down_in.data_ptr(),
        rows,
        width,
        _stream_ptr(gate_raw.device),
    )
    if rc != 0:
        raise RuntimeError(f"launch_exl3_post_swiglu_pre_had128 failed with status {rc}")
    return down_in


def fused_exl3_oproj_sandwich_mlp(
    o_raw: torch.Tensor,
    svh_o: torch.Tensor,
    w_post_attn: torch.Tensor,
    residual: torch.Tensor,
    w_pre_ffn: torch.Tensor,
    suh_gate: torch.Tensor,
    suh_up: torch.Tensor,
    gate_in: torch.Tensor,
    up_in: torch.Tensor,
    *,
    kernel_cache: Path | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the fused 6-stage o_proj + centered 4-norm sandwich + dual pre_had128 megakernel."""
    if (
        o_raw.ndim != 2
        or residual.shape != o_raw.shape
        or gate_in.shape != o_raw.shape
        or up_in.shape != o_raw.shape
        or svh_o.shape != (o_raw.shape[1],)
        or w_post_attn.shape != (o_raw.shape[1],)
        or w_pre_ffn.shape != (o_raw.shape[1],)
        or suh_gate.shape != (o_raw.shape[1],)
        or suh_up.shape != (o_raw.shape[1],)
    ):
        raise ValueError("fused_exl3_oproj_sandwich_mlp requires matching [M, H] and [H] tensors")
    if not all(t.dtype == torch.float16 for t in (o_raw, svh_o, suh_gate, suh_up, gate_in, up_in)):
        raise TypeError("fused_exl3_oproj_sandwich_mlp requires FP16 o_raw/svh/suh/gate_in/up_in")
    if not all(t.dtype == torch.bfloat16 for t in (w_post_attn, residual, w_pre_ffn)):
        raise TypeError("fused_exl3_oproj_sandwich_mlp requires BF16 norm weights and residual")
    if not all(
        t.is_contiguous()
        for t in (o_raw, svh_o, w_post_attn, residual, w_pre_ffn, suh_gate, suh_up, gate_in, up_in)
    ):
        raise ValueError("fused_exl3_oproj_sandwich_mlp requires contiguous tensors")
    rows, hidden = int(o_raw.shape[0]), int(o_raw.shape[1])
    if rows <= 0 or hidden <= 0:
        raise ValueError(f"fused_exl3_oproj_sandwich_mlp requires positive [M, H], got ({rows}, {hidden})")
    if hidden * 2 > _MAX_OPROJ_SMEM_BYTES:
        raise ValueError(f"hidden size {hidden} exceeds 48 KiB dynamic shared memory limit")
    lib = prepare_muse_glimmer_kernels(o_raw.device, kernel_cache=kernel_cache)
    rc = lib.launch_exl3_oproj_sandwich_mlp(
        o_raw.data_ptr(),
        svh_o.data_ptr(),
        w_post_attn.data_ptr(),
        residual.data_ptr(),
        w_pre_ffn.data_ptr(),
        suh_gate.data_ptr(),
        suh_up.data_ptr(),
        gate_in.data_ptr(),
        up_in.data_ptr(),
        rows,
        hidden,
        _stream_ptr(o_raw.device),
    )
    if rc != 0:
        raise RuntimeError(f"launch_exl3_oproj_sandwich_mlp failed with status {rc}")
    return residual, gate_in, up_in


def fused_exl3_trellis_post_had128_epilogue(
    gemm_out: torch.Tensor,
    svh: torch.Tensor,
    out_bf16: torch.Tensor,
    *,
    residual: torch.Tensor | None = None,
    kernel_cache: Path | str | None = None,
) -> torch.Tensor:
    """Run the fused trellis_linear post_had128 + svh + BF16 cast (+ optional residual) epilogue."""
    if gemm_out.ndim != 2 or out_bf16.shape != gemm_out.shape or svh.shape != (gemm_out.shape[1],):
        raise ValueError("fused_exl3_trellis_post_had128_epilogue requires matching [M, N] and [N] tensors")
    if gemm_out.dtype != torch.float16 or svh.dtype != torch.float16 or out_bf16.dtype != torch.bfloat16:
        raise TypeError("fused_exl3_trellis_post_had128_epilogue requires FP16 gemm_out/svh and BF16 out_bf16")
    if residual is not None:
        if residual.shape != out_bf16.shape or residual.dtype != torch.bfloat16 or not residual.is_contiguous():
            raise ValueError("fused_exl3_trellis_post_had128_epilogue residual must be contiguous BF16 [M, N]")
    if not all(t.is_contiguous() for t in (gemm_out, svh, out_bf16)):
        raise ValueError("fused_exl3_trellis_post_had128_epilogue requires contiguous tensors")
    rows, width = int(gemm_out.shape[0]), int(gemm_out.shape[1])
    if rows <= 0 or width <= 0:
        raise ValueError(f"fused_exl3_trellis_post_had128_epilogue requires positive [M, N], got ({rows}, {width})")
    lib = prepare_muse_glimmer_kernels(gemm_out.device, kernel_cache=kernel_cache)
    rc = lib.launch_exl3_trellis_post_had128_epilogue(
        gemm_out.data_ptr(),
        svh.data_ptr(),
        0 if residual is None else residual.data_ptr(),
        out_bf16.data_ptr(),
        rows,
        width,
        _stream_ptr(gemm_out.device),
    )
    if rc != 0:
        raise RuntimeError(f"launch_exl3_trellis_post_had128_epilogue failed with status {rc}")
    return out_bf16


def fused_exl3_trellis_gemv_had128(
    x_rot: torch.Tensor,
    trellis: torch.Tensor,
    svh: torch.Tensor,
    out_bf16: torch.Tensor,
    *,
    half_bits: int,
    kernel_cache: Path | str | None = None,
) -> torch.Tensor:
    """Run fused EXL3 MUL1 decode GEMV + inline Hadamard-128 * svh -> BF16 epilogue."""
    if half_bits not in _EXL3_HALF_BITS:
        raise ValueError(
            f"fused_exl3_trellis_gemv_had128 supports half_bits in {_EXL3_HALF_BITS}, got {half_bits}"
        )
    if x_rot.ndim != 2 or out_bf16.ndim != 2 or trellis.ndim != 3:
        raise ValueError("fused_exl3_trellis_gemv_had128 expects 2D x_rot/out_bf16 and 3D trellis")
    rows, in_features = int(x_rot.shape[0]), int(x_rot.shape[1])
    out_features = int(out_bf16.shape[1])
    if out_bf16.shape != (rows, out_features) or svh.shape != (out_features,):
        raise ValueError("fused_exl3_trellis_gemv_had128 shape mismatch across x_rot/svh/out_bf16")
    if rows <= 0 or in_features <= 0 or out_features <= 0 or in_features % 16 != 0 or out_features % 128 != 0:
        raise ValueError(
            f"fused_exl3_trellis_gemv_had128 requires positive M, K%16==0, N%128==0; "
            f"got M={rows}, K={in_features}, N={out_features}"
        )
    expected_trellis = (in_features // 16, out_features // 16, 8 * half_bits)
    if tuple(trellis.shape) != expected_trellis:
        raise ValueError(f"expected trellis shape {expected_trellis}, got {tuple(trellis.shape)}")
    if x_rot.dtype != torch.float16 or svh.dtype != torch.float16 or out_bf16.dtype != torch.bfloat16:
        raise TypeError("fused_exl3_trellis_gemv_had128 requires FP16 x_rot/svh and BF16 out_bf16")
    if trellis.dtype not in (torch.int16, torch.uint16):
        raise TypeError(f"fused_exl3_trellis_gemv_had128 requires int16/uint16 trellis, got {trellis.dtype}")
    if not all(t.is_contiguous() for t in (x_rot, trellis, svh, out_bf16)):
        raise ValueError("fused_exl3_trellis_gemv_had128 requires contiguous tensors")
    lib = prepare_muse_glimmer_kernels(x_rot.device, kernel_cache=kernel_cache)
    rc = lib.launch_exl3_trellis_gemv_had128(
        x_rot.data_ptr(),
        trellis.data_ptr(),
        svh.data_ptr(),
        out_bf16.data_ptr(),
        rows,
        in_features,
        out_features,
        half_bits,
        _stream_ptr(x_rot.device),
    )
    if rc != 0:
        raise RuntimeError(f"launch_exl3_trellis_gemv_had128 failed with status {rc}")
    return out_bf16


def fused_dflash2_dyn_conv2_res_norm(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    out_residual: torch.Tensor,
    out_norm: torch.Tensor,
    *,
    eps: float = 1e-5,
    kernel_cache: Path | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run fused DFlash-2 dynamic conv2 (k=2, g=16) + residual + Qwen3 RMSNorm."""
    if x.ndim != 3 or x.shape[1] != 16:
        raise ValueError(f"fused_dflash2_dyn_conv2_res_norm expects [B, 16, H] x, got {tuple(x.shape)}")
    batch, _, hidden = (int(v) for v in x.shape)
    if (
        residual.shape != x.shape
        or out_residual.shape != x.shape
        or out_norm.shape != x.shape
        or base.shape != (4, hidden)
        or weight.shape != (hidden,)
    ):
        raise ValueError("fused_dflash2_dyn_conv2_res_norm shape mismatch")
    groups = (hidden + 15) >> 4
    expected_delta = batch * 16 * 4 * groups
    if delta.ndim not in (2, 3, 4) or delta.numel() != expected_delta:
        raise ValueError(
            f"fused_dflash2_dyn_conv2_res_norm delta must have {expected_delta} elements "
            f"for [B={batch}, 16, H={hidden}], got shape {tuple(delta.shape)}"
        )
    if delta.ndim == 2 and delta.shape != (batch * 16, 4 * groups):
        raise ValueError(
            f"fused_dflash2_dyn_conv2_res_norm 2D delta must have shape "
            f"({batch * 16}, {4 * groups}), got {tuple(delta.shape)}"
        )
    if hidden <= 0 or hidden * 2 > _MAX_OPROJ_SMEM_BYTES:
        raise ValueError(f"hidden size {hidden} exceeds 48 KiB dynamic shared memory limit")
    if not all(
        t.dtype == torch.bfloat16
        for t in (x, delta, base, residual, weight, out_residual, out_norm)
    ):
        raise TypeError("fused_dflash2_dyn_conv2_res_norm requires BF16 tensors")
    if not all(t.device == x.device for t in (delta, base, residual, weight, out_residual, out_norm)):
        raise ValueError("fused_dflash2_dyn_conv2_res_norm requires all tensors on the same device")
    if not all(
        t.is_contiguous()
        for t in (x, delta, base, residual, weight, out_residual, out_norm)
    ):
        raise ValueError("fused_dflash2_dyn_conv2_res_norm requires contiguous tensors")
    lib = prepare_muse_glimmer_kernels(x.device, kernel_cache=kernel_cache)
    rc = lib.launch_dflash2_dyn_conv2_res_norm(
        x.data_ptr(),
        delta.data_ptr(),
        base.data_ptr(),
        residual.data_ptr(),
        weight.data_ptr(),
        out_residual.data_ptr(),
        out_norm.data_ptr(),
        batch,
        hidden,
        float(eps),
        _stream_ptr(x.device),
    )
    if rc != 0:
        raise RuntimeError(f"launch_dflash2_dyn_conv2_res_norm failed with status {rc}")
    return out_residual, out_norm


def fused_dflash2_selector_chain15(
    pred_cb: torch.Tensor,
    succ_cb: torch.Tensor,
    feat: torch.Tensor,
    unary: torch.Tensor,
    ids: torch.Tensor,
    init_pred: torch.Tensor,
    out_scores: torch.Tensor,
    out_toks: torch.Tensor,
    *,
    kernel_cache: Path | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run persistent 1-launch 15-position DFlash-2 candidate selector (rank=256, top_k=16)."""
    if feat.ndim != 3 or feat.shape[1:] != (15, 256):
        raise ValueError(f"fused_dflash2_selector_chain15 expects [B, 15, 256] feat, got {tuple(feat.shape)}")
    batch = int(feat.shape[0])
    if (
        batch <= 0
        or unary.shape != (batch, 15, 16)
        or ids.shape != (batch, 15, 16)
        or init_pred.shape != (batch,)
        or out_scores.shape != (batch, 15, 16)
        or out_toks.shape != (batch, 15)
    ):
        raise ValueError("fused_dflash2_selector_chain15 shape mismatch")
    if not all(t.dtype == torch.bfloat16 for t in (pred_cb, succ_cb, feat)):
        raise TypeError("fused_dflash2_selector_chain15 requires BF16 codebooks and features")
    if unary.dtype != torch.float32 or out_scores.dtype != torch.float32:
        raise TypeError("fused_dflash2_selector_chain15 requires FP32 unary and out_scores")
    if not all(t.dtype == torch.int32 for t in (ids, init_pred, out_toks)):
        raise TypeError("fused_dflash2_selector_chain15 requires int32 token ids")
    if not all(
        t.is_contiguous()
        for t in (pred_cb, succ_cb, feat, unary, ids, init_pred, out_scores, out_toks)
    ):
        raise ValueError("fused_dflash2_selector_chain15 requires contiguous tensors")
    lib = prepare_muse_glimmer_kernels(feat.device, kernel_cache=kernel_cache)
    rc = lib.launch_dflash2_selector_chain15(
        pred_cb.data_ptr(),
        succ_cb.data_ptr(),
        feat.data_ptr(),
        unary.data_ptr(),
        ids.data_ptr(),
        init_pred.data_ptr(),
        out_scores.data_ptr(),
        out_toks.data_ptr(),
        batch,
        _stream_ptr(feat.device),
    )
    if rc != 0:
        raise RuntimeError(f"launch_dflash2_selector_chain15 failed with status {rc}")
    return out_scores, out_toks


def fused_dflash2_head_shortlist_v4(
    logits: torch.Tensor,
    part_v: torch.Tensor,
    part_i: torch.Tensor,
    out_v: torch.Tensor,
    out_i: torch.Tensor,
    *,
    num_slices: int = 16,
    ratio: float = 0.05,
    cap: float = 20.0,
    kernel_cache: Path | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run streaming 2-stage DFlash-2 LM-head top-16 shortlist with deferred softcap."""
    if logits.ndim != 2:
        raise ValueError(f"fused_dflash2_head_shortlist_v4 expects [B, V] logits, got {tuple(logits.shape)}")
    batch, vocab = int(logits.shape[0]), int(logits.shape[1])
    if batch <= 0 or vocab <= 0 or num_slices <= 0 or num_slices > 16:
        raise ValueError(f"invalid shortlist geometry: B={batch}, V={vocab}, S={num_slices}")
    if (
        out_v.shape != (batch, 16)
        or out_i.shape != (batch, 16)
        or part_v.numel() < batch * num_slices * 16
        or part_i.numel() < batch * num_slices * 16
    ):
        raise ValueError("fused_dflash2_head_shortlist_v4 buffer shape mismatch")
    if logits.dtype != torch.bfloat16 or part_v.dtype != torch.float32 or out_v.dtype != torch.float32:
        raise TypeError("fused_dflash2_head_shortlist_v4 requires BF16 logits and FP32 value buffers")
    if part_i.dtype != torch.int32 or out_i.dtype != torch.int32:
        raise TypeError("fused_dflash2_head_shortlist_v4 requires int32 index buffers")
    if not all(t.is_contiguous() for t in (logits, part_v, part_i, out_v, out_i)):
        raise ValueError("fused_dflash2_head_shortlist_v4 requires contiguous tensors")
    lib = prepare_muse_glimmer_kernels(logits.device, kernel_cache=kernel_cache)
    rc = lib.launch_dflash2_head_shortlist_v4(
        logits.data_ptr(),
        part_v.data_ptr(),
        part_i.data_ptr(),
        out_v.data_ptr(),
        out_i.data_ptr(),
        batch,
        vocab,
        int(num_slices),
        float(ratio),
        float(cap),
        _stream_ptr(logits.device),
    )
    if rc != 0:
        raise RuntimeError(f"launch_dflash2_head_shortlist_v4 failed with status {rc}")
    return out_v, out_i


def fused_exl3_trellis_gemv_k4_splitk(
    x_rot: torch.Tensor,
    trellis: torch.Tensor,
    svh: torch.Tensor,
    c_tmp: torch.Tensor,
    out_bf16: torch.Tensor,
    *,
    residual: torch.Tensor | None = None,
    split_k: int = 4,
    kernel_cache: Path | str | None = None,
) -> torch.Tensor:
    """Run race-free 2-stage split-K EXL3 4.0 bpw decode GEMV with post-Had128 and residual add."""
    if x_rot.ndim != 2 or out_bf16.ndim != 2:
        raise ValueError("fused_exl3_trellis_gemv_k4_splitk expects 2D [M, K] and [M, N] tensors")
    m, k = int(x_rot.shape[0]), int(x_rot.shape[1])
    n = int(out_bf16.shape[1])
    if m <= 0 or k <= 0 or n <= 0 or (k & 15) != 0 or (n & 127) != 0:
        raise ValueError(f"invalid EXL3 split-K geometry: M={m}, K={k}, N={n}")
    if split_k <= 0 or split_k > (k >> 4):
        raise ValueError(f"invalid split_k={split_k} for K={k}")
    if out_bf16.shape != (m, n) or svh.shape != (n,) or c_tmp.numel() < m * split_k * n:
        raise ValueError("fused_exl3_trellis_gemv_k4_splitk buffer shape mismatch")
    if residual is not None and (residual.shape != (m, n) or residual.dtype != torch.bfloat16 or not residual.is_contiguous()):
        raise ValueError("residual must be contiguous BF16 [M, N]")
    if x_rot.dtype != torch.float16 or svh.dtype != torch.float16 or out_bf16.dtype != torch.bfloat16:
        raise TypeError("fused_exl3_trellis_gemv_k4_splitk requires FP16 x_rot/svh and BF16 out_bf16")
    if c_tmp.dtype != torch.float32:
        raise TypeError("fused_exl3_trellis_gemv_k4_splitk requires FP32 c_tmp workspace")
    if not all(t.is_contiguous() for t in (x_rot, trellis, svh, c_tmp, out_bf16)):
        raise ValueError("fused_exl3_trellis_gemv_k4_splitk requires contiguous tensors")
    lib = prepare_muse_glimmer_kernels(x_rot.device, kernel_cache=kernel_cache)
    rc = lib.launch_exl3_trellis_gemv_k4_splitk(
        x_rot.data_ptr(),
        trellis.data_ptr(),
        svh.data_ptr(),
        0 if residual is None else residual.data_ptr(),
        c_tmp.data_ptr(),
        out_bf16.data_ptr(),
        m,
        k,
        n,
        int(split_k),
        _stream_ptr(x_rot.device),
    )
    if rc != 0:
        raise RuntimeError(f"launch_exl3_trellis_gemv_k4_splitk failed with status {rc}")
    return out_bf16


def fused_exl3_trellis_gemv_k6_lmhead_quad_argmax(
    x_rot: torch.Tensor,
    trellis: torch.Tensor,
    svh: torch.Tensor,
    *,
    out_bf16: torch.Tensor | None = None,
    blk_max_v: torch.Tensor | None = None,
    blk_max_i: torch.Tensor | None = None,
    kernel_cache: Path | str | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Run zero-SMEM quad-tile EXL3 6.0 bpw lm_head GEMV with post-Had128 and optional block argmax."""
    if x_rot.ndim != 2 or svh.ndim != 1:
        raise ValueError("fused_exl3_trellis_gemv_k6_lmhead_quad_argmax expects [M, K] x_rot and [N] svh")
    m, k = int(x_rot.shape[0]), int(x_rot.shape[1])
    n = int(svh.shape[0])
    if m <= 0 or k <= 0 or n <= 0 or (k & 15) != 0 or (n & 127) != 0:
        raise ValueError(f"invalid EXL3 k6 geometry: M={m}, K={k}, N={n}")
    if out_bf16 is None and (blk_max_v is None or blk_max_i is None):
        raise ValueError("at least one of out_bf16 or (blk_max_v, blk_max_i) must be provided")
    if x_rot.dtype != torch.float16 or svh.dtype != torch.float16:
        raise TypeError("fused_exl3_trellis_gemv_k6_lmhead_quad_argmax requires FP16 x_rot and svh")
    if out_bf16 is not None and (out_bf16.shape != (m, n) or out_bf16.dtype != torch.bfloat16 or not out_bf16.is_contiguous()):
        raise ValueError("out_bf16 must be contiguous BF16 [M, N]")
    n_blks = n >> 7
    if blk_max_v is not None and (blk_max_v.numel() < m * n_blks or blk_max_v.dtype != torch.float32 or not blk_max_v.is_contiguous()):
        raise ValueError("blk_max_v must be contiguous FP32 [M, N // 128]")
    if blk_max_i is not None and (blk_max_i.numel() < m * n_blks or blk_max_i.dtype != torch.int32 or not blk_max_i.is_contiguous()):
        raise ValueError("blk_max_i must be contiguous int32 [M, N // 128]")
    if not all(t.is_contiguous() for t in (x_rot, trellis, svh)):
        raise ValueError("fused_exl3_trellis_gemv_k6_lmhead_quad_argmax requires contiguous inputs")
    lib = prepare_muse_glimmer_kernels(x_rot.device, kernel_cache=kernel_cache)
    rc = lib.launch_exl3_trellis_gemv_k6_lmhead_quad_argmax(
        x_rot.data_ptr(),
        trellis.data_ptr(),
        svh.data_ptr(),
        0 if out_bf16 is None else out_bf16.data_ptr(),
        0 if blk_max_v is None else blk_max_v.data_ptr(),
        0 if blk_max_i is None else blk_max_i.data_ptr(),
        m,
        k,
        n,
        _stream_ptr(x_rot.device),
    )
    if rc != 0:
        raise RuntimeError(f"launch_exl3_trellis_gemv_k6_lmhead_quad_argmax failed with status {rc}")
    return out_bf16, blk_max_v, blk_max_i


def fused_dflash2_nvfp4_b16_linear(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    w_scale: torch.Tensor,
    c_tmp: torch.Tensor,
    out: torch.Tensor,
    *,
    scale2: float,
    residual: torch.Tensor | None = None,
    split_k: int = 8,
    kernel_cache: Path | str | None = None,
) -> torch.Tensor:
    """Run zero-SMEM split-K W4A16_NVFP4 B=16 Tensor-Core linear GEMM (+ optional residual)."""
    if x.ndim != 2 or out.ndim != 2:
        raise ValueError("fused_dflash2_nvfp4_b16_linear expects 2D [M, K] and [M, N] tensors")
    m, k = int(x.shape[0]), int(x.shape[1])
    n = int(out.shape[1])
    if m <= 0 or m > 16 or k <= 0 or n <= 0 or (k & 127) != 0 or (n & 63) != 0:
        raise ValueError(f"invalid DFlash-2 NVFP4 linear geometry: M={m}, K={k}, N={n}")
    if split_k <= 0 or split_k > (k >> 7):
        raise ValueError(f"invalid split_k={split_k} for K={k}")
    if out.shape != (m, n) or w_packed.shape != (n, k >> 1) or w_scale.shape != (n, k >> 4):
        raise ValueError("fused_dflash2_nvfp4_b16_linear weight or output shape mismatch")
    if c_tmp.numel() < split_k * m * n or c_tmp.dtype != torch.float32:
        raise ValueError("c_tmp must be contiguous FP32 with >= split_k * M * N elements")
    if x.dtype != torch.bfloat16 or out.dtype != torch.bfloat16:
        raise TypeError("fused_dflash2_nvfp4_b16_linear requires BF16 x and out")
    if residual is not None and (residual.shape != (m, n) or residual.dtype != torch.bfloat16 or not residual.is_contiguous()):
        raise ValueError("residual must be contiguous BF16 [M, N]")
    if not all(t.is_contiguous() for t in (x, w_packed, w_scale, c_tmp, out)):
        raise ValueError("fused_dflash2_nvfp4_b16_linear requires contiguous tensors")
    lib = prepare_muse_glimmer_kernels(x.device, kernel_cache=kernel_cache)
    rc = lib.launch_dflash2_nvfp4_b16_linear(
        x.data_ptr(),
        w_packed.data_ptr(),
        w_scale.data_ptr(),
        0 if residual is None else residual.data_ptr(),
        c_tmp.data_ptr(),
        out.data_ptr(),
        m,
        k,
        n,
        int(split_k),
        float(scale2),
        _stream_ptr(x.device),
    )
    if rc != 0:
        raise RuntimeError(f"launch_dflash2_nvfp4_b16_linear failed with status {rc}")
    return out


def fused_dflash2_nvfp4_b16_swiglu(
    x: torch.Tensor,
    gate_packed: torch.Tensor,
    gate_scale: torch.Tensor,
    up_packed: torch.Tensor,
    up_scale: torch.Tensor,
    out: torch.Tensor,
    *,
    gate_scale2: float,
    up_scale2: float,
    kernel_cache: Path | str | None = None,
) -> torch.Tensor:
    """Run single-pass zero-SMEM W4A16_NVFP4 B=16 fused gate+up+SiLU*mul GEMM."""
    if x.ndim != 2 or out.ndim != 2:
        raise ValueError("fused_dflash2_nvfp4_b16_swiglu expects 2D [M, K] and [M, N] tensors")
    m, k = int(x.shape[0]), int(x.shape[1])
    n = int(out.shape[1])
    if m <= 0 or m > 16 or k <= 0 or n <= 0 or (k & 255) != 0 or (n & 31) != 0:
        raise ValueError(f"invalid DFlash-2 NVFP4 SwiGLU geometry: M={m}, K={k}, N={n}")
    if (
        out.shape != (m, n)
        or gate_packed.shape != (n, k >> 1)
        or up_packed.shape != (n, k >> 1)
        or gate_scale.shape != (n, k >> 4)
        or up_scale.shape != (n, k >> 4)
    ):
        raise ValueError("fused_dflash2_nvfp4_b16_swiglu weight or output shape mismatch")
    if x.dtype != torch.bfloat16 or out.dtype != torch.bfloat16:
        raise TypeError("fused_dflash2_nvfp4_b16_swiglu requires BF16 x and out")
    if not all(t.is_contiguous() for t in (x, gate_packed, gate_scale, up_packed, up_scale, out)):
        raise ValueError("fused_dflash2_nvfp4_b16_swiglu requires contiguous tensors")
    lib = prepare_muse_glimmer_kernels(x.device, kernel_cache=kernel_cache)
    rc = lib.launch_dflash2_nvfp4_b16_swiglu(
        x.data_ptr(),
        gate_packed.data_ptr(),
        gate_scale.data_ptr(),
        up_packed.data_ptr(),
        up_scale.data_ptr(),
        out.data_ptr(),
        m,
        k,
        n,
        float(gate_scale2),
        float(up_scale2),
        _stream_ptr(x.device),
    )
    if rc != 0:
        raise RuntimeError(f"launch_dflash2_nvfp4_b16_swiglu failed with status {rc}")
    return out


def fused_exl3_trellis_batched_tc(
    x_rot: torch.Tensor,
    trellis: torch.Tensor,
    svh: torch.Tensor,
    out_bf16: torch.Tensor,
    *,
    half_bits: int,
    split_k: int = 1,
    c_tmp: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    kernel_cache: Path | str | None = None,
) -> torch.Tensor:
    """Run batched (M=1..16+) Tensor-Core m16n8k16 EXL3 decode GEMM + inline Had128 (+ residual)."""
    if half_bits not in _EXL3_HALF_BITS:
        raise ValueError(
            f"fused_exl3_trellis_batched_tc supports half_bits in {_EXL3_HALF_BITS}, got {half_bits}"
        )
    if x_rot.ndim != 2 or out_bf16.ndim != 2 or trellis.ndim != 3:
        raise ValueError("fused_exl3_trellis_batched_tc expects 2D x_rot/out_bf16 and 3D trellis")
    m, k = int(x_rot.shape[0]), int(x_rot.shape[1])
    n = int(out_bf16.shape[1])
    if m <= 0 or k <= 0 or n <= 0 or (k & 15) != 0 or (n & 127) != 0:
        raise ValueError(
            f"fused_exl3_trellis_batched_tc requires positive M, K%16==0, N%128==0; got M={m}, K={k}, N={n}"
        )
    if split_k <= 0 or (split_k > 1 and split_k > (k >> 4)):
        raise ValueError(f"invalid split_k={split_k} for K={k}")
    if out_bf16.shape != (m, n) or svh.shape != (n,):
        raise ValueError("fused_exl3_trellis_batched_tc shape mismatch across x_rot/svh/out_bf16")
    expected_trellis = (k // 16, n // 16, 8 * half_bits)
    if tuple(trellis.shape) != expected_trellis:
        raise ValueError(f"expected trellis shape {expected_trellis}, got {tuple(trellis.shape)}")
    if x_rot.dtype != torch.float16 or svh.dtype != torch.float16 or out_bf16.dtype != torch.bfloat16:
        raise TypeError("fused_exl3_trellis_batched_tc requires FP16 x_rot/svh and BF16 out_bf16")
    if trellis.dtype not in (torch.int16, torch.uint16):
        raise TypeError(f"fused_exl3_trellis_batched_tc requires int16/uint16 trellis, got {trellis.dtype}")
    if split_k > 1:
        if c_tmp is None or c_tmp.dtype != torch.float32 or c_tmp.numel() < split_k * m * n or not c_tmp.is_contiguous():
            raise ValueError("c_tmp must be contiguous FP32 with >= split_k * M * N elements when split_k > 1")
    if residual is not None and (residual.shape != (m, n) or residual.dtype != torch.bfloat16 or not residual.is_contiguous()):
        raise ValueError("residual must be contiguous BF16 [M, N]")
    if not all(t.is_contiguous() for t in (x_rot, trellis, svh, out_bf16)):
        raise ValueError("fused_exl3_trellis_batched_tc requires contiguous tensors")
    lib = prepare_muse_glimmer_kernels(x_rot.device, kernel_cache=kernel_cache)
    rc = lib.launch_exl3_trellis_batched_tc(
        x_rot.data_ptr(),
        trellis.data_ptr(),
        svh.data_ptr(),
        0 if residual is None else residual.data_ptr(),
        0 if c_tmp is None else c_tmp.data_ptr(),
        out_bf16.data_ptr(),
        m,
        k,
        n,
        int(half_bits),
        int(split_k),
        _stream_ptr(x_rot.device),
    )
    if rc != 0:
        raise RuntimeError(f"launch_exl3_trellis_batched_tc failed with status {rc}")
    return out_bf16


def fused_gqa16_prefill_tc_fp8_swa(
    q_raw: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    out: torch.Tensor,
    *,
    gate: torch.Tensor | None = None,
    window: int = 512,
    q_offset: int = 0,
    apply_qnorm: bool = True,
    sm_scale: float | None = None,
    kernel_cache: Path | str | None = None,
) -> torch.Tensor:
    """Run single-launch Tensor-Core m16n8k16 FP8-KV GQA-16:1 SWA/NoPE prefill Flash-Attention."""
    if q_raw.ndim != 4 or out.shape != q_raw.shape or k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError("fused_gqa16_prefill_tc_fp8_swa expects 4D q/out [B, S_q, HQ, 128] and k/v [B, HKV, S_k, 128]")
    b, s_q, hq, d = (int(x) for x in q_raw.shape)
    kb, hkv, s_k, kd = (int(x) for x in k_cache.shape)
    if b <= 0 or hkv <= 0 or s_q <= 0 or s_k <= 0 or kb != b or hq != hkv * 16 or d != 128 or kd != 128:
        raise ValueError(f"invalid GQA-16 prefill geometry: q={tuple(q_raw.shape)}, k={tuple(k_cache.shape)}")
    if q_offset < 0 or q_offset >= s_k:
        raise ValueError(f"invalid q_offset={q_offset} for S_k={s_k}")
    if q_raw.dtype != torch.bfloat16 or out.dtype != torch.bfloat16:
        raise TypeError("fused_gqa16_prefill_tc_fp8_swa requires BF16 q_raw and out")
    if k_cache.dtype != torch.float8_e4m3fn or v_cache.dtype != torch.float8_e4m3fn:
        raise TypeError("fused_gqa16_prefill_tc_fp8_swa requires float8_e4m3fn k_cache and v_cache")
    if gate is not None and (gate.shape != q_raw.shape or gate.dtype != torch.bfloat16 or not gate.is_contiguous()):
        raise ValueError("gate must be contiguous BF16 matching q_raw")
    if not all(t.is_contiguous() for t in (q_raw, k_cache, v_cache, out)):
        raise ValueError("fused_gqa16_prefill_tc_fp8_swa requires contiguous tensors")
    scale = (1.0 / math.sqrt(128.0)) if sm_scale is None else float(sm_scale)
    lib = prepare_muse_glimmer_kernels(q_raw.device, kernel_cache=kernel_cache)
    rc = lib.launch_muse_gqa16_prefill_tc_fp8_swa(
        q_raw.data_ptr(),
        k_cache.data_ptr(),
        v_cache.data_ptr(),
        0 if gate is None else gate.data_ptr(),
        out.data_ptr(),
        b,
        hkv,
        s_q,
        s_k,
        int(window),
        int(q_offset),
        1 if apply_qnorm else 0,
        scale,
        _stream_ptr(q_raw.device),
    )
    if rc != 0:
        raise RuntimeError(f"launch_muse_gqa16_prefill_tc_fp8_swa failed with status {rc}")
    return out


@torch.library.custom_op("flare::muse_glimmer_oproj_sandwich_mlp", mutates_args=())
def _op_exl3_oproj_sandwich_mlp(
    o_raw: torch.Tensor,
    svh_o: torch.Tensor,
    w_post_attn: torch.Tensor,
    residual: torch.Tensor,
    w_pre_ffn: torch.Tensor,
    suh_gate: torch.Tensor,
    suh_up: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    res_out = residual.contiguous().clone()
    gate_in = torch.empty_like(o_raw)
    up_in = torch.empty_like(o_raw)
    fused_exl3_oproj_sandwich_mlp(
        o_raw, svh_o, w_post_attn, res_out, w_pre_ffn, suh_gate, suh_up, gate_in, up_in
    )
    return res_out, gate_in, up_in


@_op_exl3_oproj_sandwich_mlp.register_fake
def _fake_exl3_oproj_sandwich_mlp(
    o_raw, svh_o, w_post_attn, residual, w_pre_ffn, suh_gate, suh_up
):
    del svh_o, w_post_attn, w_pre_ffn, suh_gate, suh_up
    return torch.empty_like(residual), torch.empty_like(o_raw), torch.empty_like(o_raw)


@torch.library.custom_op("flare::muse_glimmer_post_swiglu_pre_had128", mutates_args=())
def _op_exl3_post_swiglu_pre_had128(
    gate_raw: torch.Tensor,
    up_raw: torch.Tensor,
    svh_gate: torch.Tensor,
    svh_up: torch.Tensor,
    suh_down: torch.Tensor,
) -> torch.Tensor:
    down_in = torch.empty_like(gate_raw)
    fused_exl3_post_swiglu_pre_had128(gate_raw, up_raw, svh_gate, svh_up, suh_down, down_in)
    return down_in


@_op_exl3_post_swiglu_pre_had128.register_fake
def _fake_exl3_post_swiglu_pre_had128(gate_raw, up_raw, svh_gate, svh_up, suh_down):
    del up_raw, svh_gate, svh_up, suh_down
    return torch.empty_like(gate_raw)


def op_exl3_oproj_sandwich_mlp(
    o_raw: torch.Tensor,
    svh_o: torch.Tensor,
    w_post_attn: torch.Tensor,
    residual: torch.Tensor,
    w_pre_ffn: torch.Tensor,
    suh_gate: torch.Tensor,
    suh_up: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Torch-compile traceable fused 6-stage o_proj + centered 4-norm sandwich + dual pre-Had128."""
    return _op_exl3_oproj_sandwich_mlp(
        o_raw, svh_o, w_post_attn, residual, w_pre_ffn, suh_gate, suh_up
    )


def op_exl3_post_swiglu_pre_had128(
    gate_raw: torch.Tensor,
    up_raw: torch.Tensor,
    svh_gate: torch.Tensor,
    svh_up: torch.Tensor,
    suh_down: torch.Tensor,
) -> torch.Tensor:
    """Torch-compile traceable fused 5-stage EXL3 MLP post-Had128 + SwiGLU + pre-Had128."""
    return _op_exl3_post_swiglu_pre_had128(gate_raw, up_raw, svh_gate, svh_up, suh_down)


def fused_exl3_down_sandwich_qkvg(
    down_raw: torch.Tensor | None,
    svh_down: torch.Tensor | None,
    w_post_ffn: torch.Tensor | None,
    residual: torch.Tensor,
    w_next_in: torch.Tensor | None,
    suh_q: torch.Tensor | None,
    suh_k: torch.Tensor | None,
    suh_v: torch.Tensor | None,
    suh_g: torch.Tensor | None,
    q_in: torch.Tensor | None,
    k_in: torch.Tensor | None,
    v_in: torch.Tensor | None,
    g_in: torch.Tensor | None,
    *,
    eps_post: float = 1e-8,
    eps_pre: float = 1e-5,
    kernel_cache: Path | str | None = None,
) -> torch.Tensor:
    """Run fused MLP down_proj post-Had128 + centered post_ffn_norm + residual + next input_layernorm + quad pre-Had128."""
    if residual.ndim != 2:
        raise ValueError("fused_exl3_down_sandwich_qkvg expects 2D residual [M, H]")
    m, h = int(residual.shape[0]), int(residual.shape[1])
    if m <= 0 or h <= 0 or h * 2 > _MAX_OPROJ_SMEM_BYTES:
        raise ValueError(f"unsupported shape for fused_exl3_down_sandwich_qkvg: M={m}, H={h}")
    if residual.dtype != torch.bfloat16 or not residual.is_contiguous():
        raise ValueError("residual must be contiguous BF16 [M, H]")
    if down_raw is not None:
        if svh_down is None or w_post_ffn is None:
            raise ValueError("down_raw requires svh_down and w_post_ffn")
        if down_raw.shape != (m, h) or down_raw.dtype != torch.float16 or not down_raw.is_contiguous():
            raise ValueError("down_raw must be contiguous FP16 [M, H]")
        if svh_down.shape != (h,) or svh_down.dtype != torch.float16 or not svh_down.is_contiguous():
            raise ValueError("svh_down must be contiguous FP16 [H]")
        if w_post_ffn.shape != (h,) or w_post_ffn.dtype != torch.bfloat16 or not w_post_ffn.is_contiguous():
            raise ValueError("w_post_ffn must be contiguous BF16 [H]")
    if q_in is not None:
        if any(x is None for x in (w_next_in, suh_q, suh_k, suh_v, suh_g, k_in, v_in, g_in)):
            raise ValueError("q_in requires w_next_in, suh_{q,k,v,g}, and {k,v,g}_in")
        if w_next_in.shape != (h,) or w_next_in.dtype != torch.bfloat16 or not w_next_in.is_contiguous():
            raise ValueError("w_next_in must be contiguous BF16 [H]")
        for name, t in (("suh_q", suh_q), ("suh_k", suh_k), ("suh_v", suh_v), ("suh_g", suh_g)):
            if t.shape != (h,) or t.dtype != torch.float16 or not t.is_contiguous():
                raise ValueError(f"{name} must be contiguous FP16 [H]")
        for name, t in (("q_in", q_in), ("k_in", k_in), ("v_in", v_in), ("g_in", g_in)):
            if t.shape != (m, h) or t.dtype != torch.float16 or not t.is_contiguous():
                raise ValueError(f"{name} must be contiguous FP16 [M, H]")
    elif down_raw is None:
        raise ValueError("fused_exl3_down_sandwich_qkvg requires down_raw and/or q_in")
    lib = prepare_muse_glimmer_kernels(residual.device, kernel_cache=kernel_cache)
    rc = lib.launch_exl3_down_sandwich_qkvg(
        0 if down_raw is None else down_raw.data_ptr(),
        0 if svh_down is None else svh_down.data_ptr(),
        0 if w_post_ffn is None else w_post_ffn.data_ptr(),
        residual.data_ptr(),
        0 if w_next_in is None else w_next_in.data_ptr(),
        0 if suh_q is None else suh_q.data_ptr(),
        0 if suh_k is None else suh_k.data_ptr(),
        0 if suh_v is None else suh_v.data_ptr(),
        0 if suh_g is None else suh_g.data_ptr(),
        0 if q_in is None else q_in.data_ptr(),
        0 if k_in is None else k_in.data_ptr(),
        0 if v_in is None else v_in.data_ptr(),
        0 if g_in is None else g_in.data_ptr(),
        m,
        h,
        float(eps_post),
        float(eps_pre),
        _stream_ptr(residual.device),
    )
    if rc != 0:
        raise RuntimeError(f"launch_exl3_down_sandwich_qkvg failed with status {rc}")
    return residual


def fused_exl3_sigmoid_gate_pre_had128(
    attended: torch.Tensor,
    gate: torch.Tensor,
    suh_o: torch.Tensor,
    o_in: torch.Tensor,
    *,
    kernel_cache: Path | str | None = None,
) -> torch.Tensor:
    """Run fused bf16(attended * bf16(sigmoid(gate))) * suh_o + pre-Had128 -> FP16 [M, D]."""
    if attended.ndim != 2 or gate.shape != attended.shape or o_in.shape != attended.shape:
        raise ValueError("fused_exl3_sigmoid_gate_pre_had128 expects matching 2D attended, gate, and o_in")
    m, d = int(attended.shape[0]), int(attended.shape[1])
    if m <= 0 or d <= 0:
        raise ValueError(f"invalid shape for fused_exl3_sigmoid_gate_pre_had128: M={m}, D={d}")
    if attended.dtype != torch.bfloat16 or gate.dtype != torch.bfloat16:
        raise TypeError("attended and gate must be BF16")
    if suh_o.shape != (d,) or suh_o.dtype != torch.float16 or o_in.dtype != torch.float16:
        raise ValueError("suh_o must be FP16 [D] and o_in must be FP16 [M, D]")
    if not all(t.is_contiguous() for t in (attended, gate, suh_o, o_in)):
        raise ValueError("fused_exl3_sigmoid_gate_pre_had128 requires contiguous tensors")
    lib = prepare_muse_glimmer_kernels(attended.device, kernel_cache=kernel_cache)
    rc = lib.launch_exl3_sigmoid_gate_pre_had128(
        attended.data_ptr(),
        gate.data_ptr(),
        suh_o.data_ptr(),
        o_in.data_ptr(),
        m,
        d,
        _stream_ptr(attended.device),
    )
    if rc != 0:
        raise RuntimeError(f"launch_exl3_sigmoid_gate_pre_had128 failed with status {rc}")
    return o_in


def fused_muse_head_norm_rope_qk(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    *,
    eps: float,
    q_scale: float,
    rotary_dim: int = 0,
    positions: torch.Tensor | None = None,
    inv_freq: torch.Tensor | None = None,
    kernel_cache: Path | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run fused weightless Q/K RMSNorm + q_scale + optional split-half RoPE (head_dim=128)."""
    if q_in.ndim != 3 or k_in.ndim != 3 or q_in.shape[-1] != 128 or k_in.shape[-1] != 128:
        raise ValueError("fused_muse_head_norm_rope_qk expects 3D [tokens, heads, 128] q_in and k_in")
    tokens, n_q, _ = (int(x) for x in q_in.shape)
    k_tok, n_k, _ = (int(x) for x in k_in.shape)
    if tokens <= 0 or k_tok != tokens or n_q <= 0 or n_k <= 0:
        raise ValueError(f"shape mismatch: q_in={tuple(q_in.shape)}, k_in={tuple(k_in.shape)}")
    if q_out.shape != (tokens, n_q, 128) or k_out.shape != (tokens, n_k, 128):
        raise ValueError("q_out/k_out shape mismatch")
    if any(t.dtype != torch.bfloat16 for t in (q_in, k_in, q_out, k_out)):
        raise TypeError("fused_muse_head_norm_rope_qk requires BF16 Q/K tensors")
    if q_in.stride(-1) != 1 or q_in.stride(1) != 128 or k_in.stride(-1) != 1 or k_in.stride(1) != 128:
        raise ValueError("q_in/k_in must have contiguous head dimensions")
    if not (q_out.is_contiguous() and k_out.is_contiguous()):
        raise ValueError("q_out and k_out must be contiguous")
    q_tok_stride = int(q_in.stride(0))
    k_tok_stride = int(k_in.stride(0))
    if (q_tok_stride & 3) != 0 or (k_tok_stride & 3) != 0:
        raise ValueError("q_in/k_in token strides must be multiples of 4 BF16 elements")
    rdim = int(rotary_dim)
    if rdim < 0 or rdim > 128 or (rdim & 1) != 0:
        raise ValueError(f"rotary_dim must be even in [0, 128], got {rdim}")
    if rdim > 0:
        if positions is None or inv_freq is None:
            raise ValueError("rotary_dim > 0 requires positions and inv_freq")
        if positions.dtype != torch.int64 or positions.shape[0] < tokens or not positions.is_contiguous():
            raise ValueError("positions must be contiguous int64 with length >= tokens")
        if inv_freq.dtype != torch.float32 or inv_freq.shape != (rdim // 2,) or not inv_freq.is_contiguous():
            raise ValueError("inv_freq must be contiguous float32 [rotary_dim // 2]")
    lib = prepare_muse_glimmer_kernels(q_in.device, kernel_cache=kernel_cache)
    rc = lib.launch_muse_head_norm_rope_qk(
        q_in.data_ptr(),
        k_in.data_ptr(),
        0 if rdim == 0 else positions.data_ptr(),
        0 if rdim == 0 else inv_freq.data_ptr(),
        q_out.data_ptr(),
        k_out.data_ptr(),
        tokens,
        n_q,
        n_k,
        rdim,
        float(eps),
        float(q_scale),
        q_tok_stride,
        k_tok_stride,
        _stream_ptr(q_in.device),
    )
    if rc != 0:
        raise RuntimeError(f"launch_muse_head_norm_rope_qk failed with status {rc}")
    return q_out, k_out


@torch.library.custom_op("flare::muse_glimmer_down_sandwich_qkvg", mutates_args=())
def _op_exl3_down_sandwich_qkvg(
    down_raw: torch.Tensor,
    svh_down: torch.Tensor,
    w_post_ffn: torch.Tensor,
    residual: torch.Tensor,
    w_next_in: torch.Tensor,
    suh_q: torch.Tensor,
    suh_k: torch.Tensor,
    suh_v: torch.Tensor,
    suh_g: torch.Tensor,
    eps_post: float,
    eps_pre: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    res_out = residual.contiguous().clone()
    q_in = torch.empty_like(down_raw)
    k_in = torch.empty_like(down_raw)
    v_in = torch.empty_like(down_raw)
    g_in = torch.empty_like(down_raw)
    fused_exl3_down_sandwich_qkvg(
        down_raw, svh_down, w_post_ffn, res_out,
        w_next_in, suh_q, suh_k, suh_v, suh_g,
        q_in, k_in, v_in, g_in,
        eps_post=eps_post, eps_pre=eps_pre,
    )
    return res_out, q_in, k_in, v_in, g_in


@_op_exl3_down_sandwich_qkvg.register_fake
def _fake_exl3_down_sandwich_qkvg(
    down_raw, svh_down, w_post_ffn, residual, w_next_in, suh_q, suh_k, suh_v, suh_g, eps_post, eps_pre
):
    del svh_down, w_post_ffn, w_next_in, suh_q, suh_k, suh_v, suh_g, eps_post, eps_pre
    return (
        torch.empty_like(residual),
        torch.empty_like(down_raw),
        torch.empty_like(down_raw),
        torch.empty_like(down_raw),
        torch.empty_like(down_raw),
    )


@torch.library.custom_op("flare::muse_glimmer_in_norm_qkvg", mutates_args=())
def _op_exl3_in_norm_qkvg(
    residual: torch.Tensor,
    w_next_in: torch.Tensor,
    suh_q: torch.Tensor,
    suh_k: torch.Tensor,
    suh_v: torch.Tensor,
    suh_g: torch.Tensor,
    eps_pre: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    shape = residual.shape
    q_in = torch.empty(shape, dtype=torch.float16, device=residual.device)
    k_in = torch.empty(shape, dtype=torch.float16, device=residual.device)
    v_in = torch.empty(shape, dtype=torch.float16, device=residual.device)
    g_in = torch.empty(shape, dtype=torch.float16, device=residual.device)
    fused_exl3_down_sandwich_qkvg(
        None, None, None, residual.contiguous(),
        w_next_in, suh_q, suh_k, suh_v, suh_g,
        q_in, k_in, v_in, g_in,
        eps_pre=eps_pre,
    )
    return q_in, k_in, v_in, g_in


@_op_exl3_in_norm_qkvg.register_fake
def _fake_exl3_in_norm_qkvg(residual, w_next_in, suh_q, suh_k, suh_v, suh_g, eps_pre):
    del w_next_in, suh_q, suh_k, suh_v, suh_g, eps_pre
    out = lambda: torch.empty(residual.shape, dtype=torch.float16, device=residual.device)
    return out(), out(), out(), out()


@torch.library.custom_op("flare::muse_glimmer_down_post_ffn_res", mutates_args=())
def _op_exl3_down_post_ffn_res(
    down_raw: torch.Tensor,
    svh_down: torch.Tensor,
    w_post_ffn: torch.Tensor,
    residual: torch.Tensor,
    eps_post: float,
) -> torch.Tensor:
    res_out = residual.contiguous().clone()
    fused_exl3_down_sandwich_qkvg(
        down_raw, svh_down, w_post_ffn, res_out,
        None, None, None, None, None, None, None, None, None,
        eps_post=eps_post,
    )
    return res_out


@_op_exl3_down_post_ffn_res.register_fake
def _fake_exl3_down_post_ffn_res(down_raw, svh_down, w_post_ffn, residual, eps_post):
    del down_raw, svh_down, w_post_ffn, eps_post
    return torch.empty_like(residual)


@torch.library.custom_op("flare::muse_glimmer_sigmoid_gate_pre_had128", mutates_args=())
def _op_exl3_sigmoid_gate_pre_had128(
    attended: torch.Tensor,
    gate: torch.Tensor,
    suh_o: torch.Tensor,
) -> torch.Tensor:
    o_in = torch.empty(attended.shape, dtype=torch.float16, device=attended.device)
    fused_exl3_sigmoid_gate_pre_had128(attended, gate, suh_o, o_in)
    return o_in


@_op_exl3_sigmoid_gate_pre_had128.register_fake
def _fake_exl3_sigmoid_gate_pre_had128(attended, gate, suh_o):
    del gate, suh_o
    return torch.empty(attended.shape, dtype=torch.float16, device=attended.device)


@torch.library.custom_op("flare::muse_glimmer_dflash2_dyn_conv2_res_norm", mutates_args=())
def _op_dflash2_dyn_conv2_res_norm(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    out_res = torch.empty_like(x)
    out_norm = torch.empty_like(x)
    fused_dflash2_dyn_conv2_res_norm(x, delta, base, residual, weight, out_res, out_norm, eps=eps)
    return out_res, out_norm


@_op_dflash2_dyn_conv2_res_norm.register_fake
def _fake_dflash2_dyn_conv2_res_norm(x, delta, base, residual, weight, eps):
    del delta, base, residual, weight, eps
    return torch.empty_like(x), torch.empty_like(x)


@torch.library.custom_op("flare::muse_glimmer_head_norm_rope_qk", mutates_args=())
def _op_muse_head_norm_rope_qk(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    rotary_dim: int,
    eps: float,
    q_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    q_out = torch.empty((q_in.shape[0], q_in.shape[1], 128), dtype=torch.bfloat16, device=q_in.device)
    k_out = torch.empty((k_in.shape[0], k_in.shape[1], 128), dtype=torch.bfloat16, device=k_in.device)
    fused_muse_head_norm_rope_qk(
        q_in, k_in, q_out, k_out,
        eps=eps, q_scale=q_scale, rotary_dim=rotary_dim,
        positions=positions if rotary_dim > 0 else None,
        inv_freq=inv_freq if rotary_dim > 0 else None,
    )
    return q_out, k_out


@_op_muse_head_norm_rope_qk.register_fake
def _fake_muse_head_norm_rope_qk(q_in, k_in, positions, inv_freq, rotary_dim, eps, q_scale):
    del positions, inv_freq, rotary_dim, eps, q_scale
    return (
        torch.empty((q_in.shape[0], q_in.shape[1], 128), dtype=torch.bfloat16, device=q_in.device),
        torch.empty((k_in.shape[0], k_in.shape[1], 128), dtype=torch.bfloat16, device=k_in.device),
    )


def op_exl3_down_sandwich_qkvg(
    down_raw: torch.Tensor,
    svh_down: torch.Tensor,
    w_post_ffn: torch.Tensor,
    residual: torch.Tensor,
    w_next_in: torch.Tensor,
    suh_q: torch.Tensor,
    suh_k: torch.Tensor,
    suh_v: torch.Tensor,
    suh_g: torch.Tensor,
    *,
    eps_post: float = 1e-8,
    eps_pre: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Torch-compile traceable fused MLP down post-Had128 + centered norm sandwich + quad pre-Had128."""
    return _op_exl3_down_sandwich_qkvg(
        down_raw, svh_down, w_post_ffn, residual, w_next_in, suh_q, suh_k, suh_v, suh_g,
        float(eps_post), float(eps_pre),
    )


def op_exl3_in_norm_qkvg(
    residual: torch.Tensor,
    w_next_in: torch.Tensor,
    suh_q: torch.Tensor,
    suh_k: torch.Tensor,
    suh_v: torch.Tensor,
    suh_g: torch.Tensor,
    *,
    eps_pre: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Torch-compile traceable fused centered input_layernorm + quad pre-Had128 (layer 0 entry)."""
    return _op_exl3_in_norm_qkvg(residual, w_next_in, suh_q, suh_k, suh_v, suh_g, float(eps_pre))


def op_exl3_down_post_ffn_res(
    down_raw: torch.Tensor,
    svh_down: torch.Tensor,
    w_post_ffn: torch.Tensor,
    residual: torch.Tensor,
    *,
    eps_post: float = 1e-8,
) -> torch.Tensor:
    """Torch-compile traceable fused MLP down post-Had128 + centered post_ffn_norm + residual (final layer exit)."""
    return _op_exl3_down_post_ffn_res(down_raw, svh_down, w_post_ffn, residual, float(eps_post))


def op_exl3_sigmoid_gate_pre_had128(
    attended: torch.Tensor,
    gate: torch.Tensor,
    suh_o: torch.Tensor,
) -> torch.Tensor:
    """Torch-compile traceable fused attention sigmoid gate + suh_o + pre-Had128."""
    return _op_exl3_sigmoid_gate_pre_had128(attended, gate, suh_o)


def op_dflash2_dyn_conv2_res_norm(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Torch-compile traceable fused DFlash-2 dynamic conv2 + residual add + RMSNorm."""
    return _op_dflash2_dyn_conv2_res_norm(x, delta, base, residual, weight, float(eps))


def op_muse_head_norm_rope_qk(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    *,
    rotary_dim: int,
    eps: float,
    q_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Torch-compile traceable fused weightless Q/K RMSNorm + q_scale + split-half RoPE (head_dim=128)."""
    return _op_muse_head_norm_rope_qk(
        q_in, k_in, positions, inv_freq, int(rotary_dim), float(eps), float(q_scale)
    )


def _validate_trellis_pair(
    k_trellis: torch.Tensor, v_trellis: torch.Tensor, k: int, n: int, *, half_bits: int = 8
) -> tuple[torch.Tensor, torch.Tensor]:
    if half_bits not in _EXL3_HALF_BITS:
        raise ValueError(f"half_bits must be one of {_EXL3_HALF_BITS}, got {half_bits}")
    tile_i16 = 8 * half_bits
    expected_bytes = (k // 16) * (n // 16) * tile_i16 * 2
    out: list[torch.Tensor] = []
    for name, t in (("k_trellis", k_trellis), ("v_trellis", v_trellis)):
        if t.dtype not in (torch.int16, torch.uint16, torch.int32) or not t.is_contiguous():
            raise ValueError(f"{name} must be contiguous int16/uint16/int32")
        if t.numel() * t.element_size() != expected_bytes:
            raise ValueError(
                f"{name}: expected {expected_bytes} bytes for half_bits={half_bits} (K={k}, N={n})"
            )
        reshaped = t.view(torch.int16).view(k // 16, n // 16, tile_i16) if t.ndim == 1 else t
        if tuple(reshaped.shape) != (k // 16, n // 16, tile_i16):
            raise ValueError(
                f"{name}: expected shape ({k // 16}, {n // 16}, {tile_i16}), got {tuple(reshaped.shape)}"
            )
        out.append(reshaped)
    return out[0], out[1]


def _validate_k4_trellis_pair(
    k_trellis: torch.Tensor, v_trellis: torch.Tensor, k: int, n: int
) -> tuple[torch.Tensor, torch.Tensor]:
    return _validate_trellis_pair(k_trellis, v_trellis, k, n, half_bits=8)


def fused_exl3_kv_pair_2stage(
    x_rot_k: torch.Tensor,
    x_rot_v: torch.Tensor,
    k_trellis: torch.Tensor,
    v_trellis: torch.Tensor,
    k_svh: torch.Tensor,
    v_svh: torch.Tensor,
    c_tmp: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    *,
    half_bits: int = 8,
    split_k: int = 32,
    kernel_cache: Path | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run atomic-free 2-stage deterministic fused K+V EXL3 MUL1 projection (3.0-6.0 bpw) with inline Had128."""
    if x_rot_k.ndim != 2 or x_rot_v.shape != x_rot_k.shape:
        raise ValueError("x_rot_k and x_rot_v must be matching 2D [M, K] tensors")
    if k_out.ndim != 2 or v_out.shape != k_out.shape:
        raise ValueError("k_out and v_out must be matching 2D [M, N] tensors")
    m, k = int(x_rot_k.shape[0]), int(x_rot_k.shape[1])
    n = int(k_out.shape[1])
    if k_out.shape[0] != m or m <= 0 or k <= 0 or n <= 0 or (k & 15) != 0 or (n & 127) != 0:
        raise ValueError(f"invalid shapes M={m}, K={k}, N={n}")
    if split_k <= 0 or split_k > (k >> 4):
        raise ValueError(f"invalid split_k={split_k} for K={k}")
    if any(t.dtype != torch.float16 or not t.is_contiguous() for t in (x_rot_k, x_rot_v, k_svh, v_svh)):
        raise ValueError("x_rot_k, x_rot_v, k_svh, v_svh must be contiguous FP16 tensors")
    if k_svh.shape != (n,) or v_svh.shape != (n,):
        raise ValueError("k_svh and v_svh must have shape (N,)")
    if any(t.dtype != torch.bfloat16 or not t.is_contiguous() for t in (k_out, v_out)):
        raise ValueError("k_out and v_out must be contiguous BF16 tensors")
    k_trellis, v_trellis = _validate_trellis_pair(k_trellis, v_trellis, k, n, half_bits=int(half_bits))
    m_blks = (m + 15) >> 4
    total_groups = (n >> 7) * 2
    if c_tmp.dtype != torch.float32 or not c_tmp.is_contiguous() or c_tmp.numel() < m_blks * total_groups * split_k * 16 * 128:
        raise ValueError("c_tmp buffer too small, non-contiguous, or wrong dtype")
    lib = prepare_muse_glimmer_kernels(x_rot_k.device, kernel_cache=kernel_cache)
    rc = lib.launch_exl3_kv_pair_2stage_had128(
        x_rot_k.data_ptr(),
        x_rot_v.data_ptr(),
        k_trellis.data_ptr(),
        v_trellis.data_ptr(),
        k_svh.data_ptr(),
        v_svh.data_ptr(),
        c_tmp.data_ptr(),
        k_out.data_ptr(),
        v_out.data_ptr(),
        m,
        k,
        n,
        int(half_bits),
        int(split_k),
        _stream_ptr(x_rot_k.device),
    )
    if rc != 0:
        raise RuntimeError(f"launch_exl3_kv_pair_2stage_had128 failed with status {rc}")
    return k_out, v_out


def fused_exl3_kv_pair_k4_2stage(
    x_rot_k: torch.Tensor,
    x_rot_v: torch.Tensor,
    k_trellis: torch.Tensor,
    v_trellis: torch.Tensor,
    k_svh: torch.Tensor,
    v_svh: torch.Tensor,
    c_tmp: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    *,
    split_k: int = 32,
    kernel_cache: Path | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run atomic-free 2-stage deterministic fused K+V EXL3 4.0 bpw projection with inline Had128."""
    return fused_exl3_kv_pair_2stage(
        x_rot_k,
        x_rot_v,
        k_trellis,
        v_trellis,
        k_svh,
        v_svh,
        c_tmp,
        k_out,
        v_out,
        half_bits=8,
        split_k=split_k,
        kernel_cache=kernel_cache,
    )


@torch.library.custom_op(
    "flare::muse_glimmer_kv_pair_k4_bf16_into",
    mutates_args=("x_rot_k", "x_rot_v", "c_tmp", "k_out", "v_out"),
)
def _op_exl3_kv_pair_k4_bf16_into(
    x_bf16: torch.Tensor,
    k_suh: torch.Tensor,
    v_suh: torch.Tensor,
    k_trellis: torch.Tensor,
    v_trellis: torch.Tensor,
    k_svh: torch.Tensor,
    v_svh: torch.Tensor,
    x_rot_k: torch.Tensor,
    x_rot_v: torch.Tensor,
    c_tmp: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    split_k: int,
) -> None:
    from hyperflare_recipes.components.trellis_linear import had128_pre_scale

    had128_pre_scale(x_bf16, k_suh, x_rot_k)
    had128_pre_scale(x_bf16, v_suh, x_rot_v)
    fused_exl3_kv_pair_k4_2stage(
        x_rot_k, x_rot_v, k_trellis, v_trellis, k_svh, v_svh, c_tmp, k_out, v_out, split_k=split_k
    )


@_op_exl3_kv_pair_k4_bf16_into.register_fake
def _fake_exl3_kv_pair_k4_bf16_into(
    x_bf16, k_suh, v_suh, k_trellis, v_trellis, k_svh, v_svh, x_rot_k, x_rot_v, c_tmp, k_out, v_out, split_k
) -> None:
    del x_bf16, k_suh, v_suh, k_trellis, v_trellis, k_svh, v_svh
    del x_rot_k, x_rot_v, c_tmp, k_out, v_out, split_k


def op_exl3_kv_pair_k4_bf16_into(
    x_bf16: torch.Tensor,
    k_suh: torch.Tensor,
    v_suh: torch.Tensor,
    k_trellis: torch.Tensor,
    v_trellis: torch.Tensor,
    k_svh: torch.Tensor,
    v_svh: torch.Tensor,
    x_rot_k: torch.Tensor,
    x_rot_v: torch.Tensor,
    c_tmp: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    *,
    split_k: int = 32,
) -> None:
    """In-place pre-Had128 + atomic-free 2-stage fused K+V EXL3 4.0 bpw projection for Helios."""
    _op_exl3_kv_pair_k4_bf16_into(
        x_bf16, k_suh, v_suh, k_trellis, v_trellis, k_svh, v_svh,
        x_rot_k, x_rot_v, c_tmp, k_out, v_out, int(split_k),
    )


@torch.library.custom_op(
    "flare::muse_glimmer_kv_pair_k4_2stage_into",
    mutates_args=("c_tmp", "k_out", "v_out"),
)
def _op_exl3_kv_pair_k4_2stage_into(
    x_rot_k: torch.Tensor,
    x_rot_v: torch.Tensor,
    k_trellis: torch.Tensor,
    v_trellis: torch.Tensor,
    k_svh: torch.Tensor,
    v_svh: torch.Tensor,
    c_tmp: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    split_k: int,
) -> None:
    fused_exl3_kv_pair_k4_2stage(
        x_rot_k, x_rot_v, k_trellis, v_trellis, k_svh, v_svh, c_tmp, k_out, v_out, split_k=split_k
    )


@_op_exl3_kv_pair_k4_2stage_into.register_fake
def _fake_exl3_kv_pair_k4_2stage_into(
    x_rot_k, x_rot_v, k_trellis, v_trellis, k_svh, v_svh, c_tmp, k_out, v_out, split_k
) -> None:
    del x_rot_k, x_rot_v, k_trellis, v_trellis, k_svh, v_svh, c_tmp, k_out, v_out, split_k


def op_exl3_kv_pair_k4_2stage_into(
    x_rot_k: torch.Tensor,
    x_rot_v: torch.Tensor,
    k_trellis: torch.Tensor,
    v_trellis: torch.Tensor,
    k_svh: torch.Tensor,
    v_svh: torch.Tensor,
    c_tmp: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    *,
    split_k: int = 32,
) -> None:
    """In-place atomic-free 2-stage fused K+V EXL3 4.0 bpw projection from pre-rotated FP16 inputs."""
    _op_exl3_kv_pair_k4_2stage_into(
        x_rot_k, x_rot_v, k_trellis, v_trellis, k_svh, v_svh, c_tmp, k_out, v_out, int(split_k)
    )


@torch.library.custom_op(
    "flare::muse_glimmer_kv_pair_bf16_into",
    mutates_args=("x_rot_k", "x_rot_v", "c_tmp", "k_out", "v_out"),
)
def _op_exl3_kv_pair_bf16_into(
    x_bf16: torch.Tensor,
    k_suh: torch.Tensor,
    v_suh: torch.Tensor,
    k_trellis: torch.Tensor,
    v_trellis: torch.Tensor,
    k_svh: torch.Tensor,
    v_svh: torch.Tensor,
    x_rot_k: torch.Tensor,
    x_rot_v: torch.Tensor,
    c_tmp: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    half_bits: int,
    split_k: int,
) -> None:
    from hyperflare_recipes.components.trellis_linear import had128_pre_scale

    had128_pre_scale(x_bf16, k_suh, x_rot_k)
    had128_pre_scale(x_bf16, v_suh, x_rot_v)
    fused_exl3_kv_pair_2stage(
        x_rot_k, x_rot_v, k_trellis, v_trellis, k_svh, v_svh, c_tmp, k_out, v_out,
        half_bits=half_bits, split_k=split_k,
    )


@_op_exl3_kv_pair_bf16_into.register_fake
def _fake_exl3_kv_pair_bf16_into(
    x_bf16, k_suh, v_suh, k_trellis, v_trellis, k_svh, v_svh,
    x_rot_k, x_rot_v, c_tmp, k_out, v_out, half_bits, split_k,
) -> None:
    del x_bf16, k_suh, v_suh, k_trellis, v_trellis, k_svh, v_svh
    del x_rot_k, x_rot_v, c_tmp, k_out, v_out, half_bits, split_k


def op_exl3_kv_pair_bf16_into(
    x_bf16: torch.Tensor,
    k_suh: torch.Tensor,
    v_suh: torch.Tensor,
    k_trellis: torch.Tensor,
    v_trellis: torch.Tensor,
    k_svh: torch.Tensor,
    v_svh: torch.Tensor,
    x_rot_k: torch.Tensor,
    x_rot_v: torch.Tensor,
    c_tmp: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    *,
    half_bits: int = 8,
    split_k: int = 32,
) -> None:
    """In-place pre-Had128 + atomic-free 2-stage fused K+V EXL3 MUL1 projection (3.0-6.0 bpw)."""
    _op_exl3_kv_pair_bf16_into(
        x_bf16, k_suh, v_suh, k_trellis, v_trellis, k_svh, v_svh,
        x_rot_k, x_rot_v, c_tmp, k_out, v_out, int(half_bits), int(split_k),
    )


@torch.library.custom_op(
    "flare::muse_glimmer_kv_pair_2stage_into",
    mutates_args=("c_tmp", "k_out", "v_out"),
)
def _op_exl3_kv_pair_2stage_into(
    x_rot_k: torch.Tensor,
    x_rot_v: torch.Tensor,
    k_trellis: torch.Tensor,
    v_trellis: torch.Tensor,
    k_svh: torch.Tensor,
    v_svh: torch.Tensor,
    c_tmp: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    half_bits: int,
    split_k: int,
) -> None:
    fused_exl3_kv_pair_2stage(
        x_rot_k, x_rot_v, k_trellis, v_trellis, k_svh, v_svh, c_tmp, k_out, v_out,
        half_bits=half_bits, split_k=split_k,
    )


@_op_exl3_kv_pair_2stage_into.register_fake
def _fake_exl3_kv_pair_2stage_into(
    x_rot_k, x_rot_v, k_trellis, v_trellis, k_svh, v_svh, c_tmp, k_out, v_out, half_bits, split_k
) -> None:
    del x_rot_k, x_rot_v, k_trellis, v_trellis, k_svh, v_svh, c_tmp, k_out, v_out, half_bits, split_k


def op_exl3_kv_pair_2stage_into(
    x_rot_k: torch.Tensor,
    x_rot_v: torch.Tensor,
    k_trellis: torch.Tensor,
    v_trellis: torch.Tensor,
    k_svh: torch.Tensor,
    v_svh: torch.Tensor,
    c_tmp: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    *,
    half_bits: int = 8,
    split_k: int = 32,
) -> None:
    """In-place atomic-free 2-stage fused K+V EXL3 MUL1 projection (3.0-6.0 bpw) from pre-rotated FP16 inputs."""
    _op_exl3_kv_pair_2stage_into(
        x_rot_k, x_rot_v, k_trellis, v_trellis, k_svh, v_svh,
        c_tmp, k_out, v_out, int(half_bits), int(split_k),
    )
