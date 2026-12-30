# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline SM120a PTX, CUDA-graph parity, and SASS tests for Nemotron-3.5-Parse ViT .cs streaming."""

from __future__ import annotations

import os
import re
import shutil
import struct
import subprocess
from pathlib import Path

import cuda.bindings.driver as cuda
import cutlass.cute as cute
import pytest
import torch
from cutlass import BFloat16, Int32, Uint8
from cutlass.cute.runtime import make_ptr

from b12x._lib.compiler import clear_compile_cache
from hyperflare_recipes.recipes.nemotron_parse import cute_kernels as ck


def _compile_ptx(tmp_path: Path, subdir: str, entry, *args) -> str:
    out_dir = tmp_path / subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    cute.compile(
        entry,
        *args,
        options=(
            f"--keep-ptx --gpu-arch {os.environ.get('CUTE_DSL_ARCH', 'sm_120a')} "
            f"--dump-dir {out_dir}"
        ),
    )
    ptx_files = sorted(out_dir.glob("*.ptx"))
    assert ptx_files, f"expected PTX output in {out_dir}"
    return "\n".join(p.read_text() for p in ptx_files)


def _ptr(dtype, align: int = 16):
    return make_ptr(dtype, 256, cute.AddressSpace.gmem, assumed_align=align)


def test_nemotron_parse_vit_kernels_emit_cs_on_dead_inputs_only_ptx(
    tmp_path: Path,
) -> None:
    """Offline SM120a PTX emits ld.global.cs.v4.u32 on dead inputs only, zero st.global.cs."""
    stream = cuda.CUstream(0)

    # 1. _ResLayerNorm(add_residual=True): 1 .cs load (update), residual/weight/bias cached.
    res_add_ptx = _compile_ptx(
        tmp_path,
        "res_ln_add",
        ck._ResLayerNorm(1152, True, True, 1e-6),
        _ptr(BFloat16),
        _ptr(BFloat16),
        _ptr(BFloat16),
        _ptr(BFloat16),
        _ptr(Uint8),
        _ptr(Uint8, 4),
        _ptr(Uint8, 4),
        Int32(16),
        Int32(128),
        stream,
    )
    assert len(re.findall(r"\bld\.global\.cs\.v4\.u32\b", res_add_ptx)) == 1
    assert len(re.findall(r"\bst\.global\.cs\b", res_add_ptx)) == 0

    # _ResLayerNorm(add_residual=False): 0 .cs loads (residual stays cached).
    res_noadd_ptx = _compile_ptx(
        tmp_path,
        "res_ln_noadd",
        ck._ResLayerNorm(1152, False, True, 1e-6),
        _ptr(BFloat16),
        _ptr(BFloat16),
        _ptr(BFloat16),
        _ptr(BFloat16),
        _ptr(Uint8),
        _ptr(Uint8, 4),
        _ptr(Uint8, 4),
        Int32(16),
        Int32(128),
        stream,
    )
    assert len(re.findall(r"\bld\.global\.cs\.", res_noadd_ptx)) == 0

    # 2. _RadioQkvSplit (FP8 and BF16): 3 .cs loads (Q, K, V slices of dead qkv).
    for label, emit_fp8, out_dt in (("qkv_fp8", True, Uint8), ("qkv_bf16", False, BFloat16)):
        qkv_ptx = _compile_ptx(
            tmp_path,
            label,
            ck._RadioQkvSplit(emit_fp8),
            _ptr(BFloat16),
            _ptr(out_dt),
            _ptr(out_dt),
            _ptr(out_dt),
            Int32(16),
            stream,
        )
        assert len(re.findall(r"\bld\.global\.cs\.v4\.u32\b", qkv_ptx)) == 3
        assert len(re.findall(r"\bst\.global\.cs\b", qkv_ptx)) == 0

    # 3. _RadioAttnUnpad72: 1 .cs load (dead attn_128).
    unpad_ptx = _compile_ptx(
        tmp_path,
        "unpad72",
        ck._RadioAttnUnpad72(),
        _ptr(BFloat16),
        _ptr(Int32, 4),
        _ptr(BFloat16),
        Int32(16),
        stream,
    )
    assert len(re.findall(r"\bld\.global\.cs\.v4\.u32\b", unpad_ptx)) == 1
    assert len(re.findall(r"\bst\.global\.cs\b", unpad_ptx)) == 0

    # 4. _GeluExactMXFP8: 1 .cs load (dead inp), bias stays ld.global.nc.
    gelu_ptx = _compile_ptx(
        tmp_path,
        "gelu_mxfp8",
        ck._GeluExactMXFP8(4304, 4352),
        _ptr(BFloat16),
        _ptr(BFloat16),
        _ptr(Uint8),
        _ptr(Uint8, 4),
        _ptr(Uint8, 4),
        Int32(16),
        Int32(128),
        stream,
    )
    assert len(re.findall(r"\bld\.global\.cs\.v4\.u32\b", gelu_ptx)) == 1
    assert len(re.findall(r"\bst\.global\.cs\b", gelu_ptx)) == 0

    # 5. _RadioNeckFinalize: 1 .cs load (dead feats), summary stays ld.global.nc.
    neck_ptx = _compile_ptx(
        tmp_path,
        "neck_finalize",
        ck._RadioNeckFinalize(),
        _ptr(BFloat16),
        _ptr(BFloat16),
        _ptr(Int32, 4),
        _ptr(BFloat16),
        Int32(16),
        stream,
    )
    assert len(re.findall(r"\bld\.global\.cs\.v4\.u32\b", neck_ptx)) == 1
    assert len(re.findall(r"\bst\.global\.cs\b", neck_ptx)) == 0


def _require_sm12x() -> torch.device:
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        pytest.skip("requires FLARE_RUN_CUDA_TESTS=1")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for SM12x Nemotron-Parse tests")
    major, minor = torch.cuda.get_device_capability()
    if major != 12 or minor not in (0, 1):
        pytest.skip(f"SM12x (SM120/SM121) required, got SM{major}{minor}")
    return torch.device("cuda", torch.cuda.current_device())


def _extract_em_cuda_cubins(path: Path) -> list[bytes]:
    data = path.read_bytes()
    cubins: list[bytes] = []
    pos = 1
    while True:
        idx = data.find(b"\x7fELF", pos)
        if idx < 0:
            break
        pos = idx + 4
        if idx + 64 <= len(data) and struct.unpack_from("<H", data, idx + 18)[0] == 190:
            e_phoff, e_shoff = struct.unpack_from("<QQ", data, idx + 32)
            e_phentsize, e_phnum, e_shentsize, e_shnum = struct.unpack_from(
                "<HHHH", data, idx + 54
            )
            size = 64
            if e_shoff and e_shnum:
                size = max(size, e_shoff + e_shentsize * e_shnum)
                for s in range(e_shnum):
                    off = idx + e_shoff + s * e_shentsize
                    if off + 40 <= len(data):
                        sh_type = struct.unpack_from("<I", data, off + 4)[0]
                        sh_off, sh_sz = struct.unpack_from("<QQ", data, off + 24)
                        if sh_type != 8:
                            size = max(size, sh_off + sh_sz)
            if e_phoff and e_phnum:
                size = max(size, e_phoff + e_phentsize * e_phnum)
                for p in range(e_phnum):
                    off = idx + e_phoff + p * e_phentsize
                    if off + 40 <= len(data):
                        p_off, _, _, p_filesz = struct.unpack_from("<QQQQ", data, off + 8)
                        size = max(size, p_off + p_filesz)
            end = min(len(data), idx + size)
            cubins.append(data[idx:end])
            pos = end
    return cubins


def _find_cuobjdump() -> str | None:
    found = shutil.which("cuobjdump")
    if found:
        return found
    for cand in ("/usr/local/cuda/bin/cuobjdump",):
        if Path(cand).is_file():
            return cand
    return None


def _audit_obj_sass(cuobjdump: str, obj_path: Path, tmp_path: Path) -> dict[str, object]:
    cubins = _extract_em_cuda_cubins(obj_path)
    assert cubins, f"no EM_CUDA cubin found in {obj_path}"
    tmp_path.mkdir(parents=True, exist_ok=True)
    cubin_path = tmp_path / (obj_path.stem + ".cubin")
    cubin_path.write_bytes(cubins[0])
    res = subprocess.check_output(
        [cuobjdump, "--dump-resource-usage", str(cubin_path)], text=True
    )
    sass = subprocess.check_output(
        [cuobjdump, "--dump-sass", str(cubin_path)], text=True
    )
    fn_match = re.search(r"Function\s+([^\s:]+)", res)
    reg = max((int(m) for m in re.findall(r"REG:(\d+)", res)), default=0)
    stack = max((int(m) for m in re.findall(r"STACK:(\d+)", res)), default=0)
    opcodes = [
        m.group(1)
        for line in sass.splitlines()
        if (m := re.search(r"\*/\s*(?:@!?P\d+\s+)?([A-Z0-9_.]+)", line))
    ]
    return {
        "fn": fn_match.group(1) if fn_match else obj_path.stem,
        "reg": reg,
        "stack": stack,
        "ldg128_ef": sum(
            op.startswith("LDG.E") and ".128" in op and ".EF" in op for op in opcodes
        ),
        "stg_ef": sum(op.startswith("STG.E") and ".EF" in op for op in opcodes),
    }


def test_nemotron_parse_vit_cs_cubin_sass_and_cudagraph_cuda(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify live SASS (LDG.E*.EF.128, STACK:0, STG.EF:0) and stream-synced CUDA graph replay."""
    device = _require_sm12x()
    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        pytest.skip("cuobjdump unavailable")

    cache_dir = tmp_path / "cubin_cache"
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))
    clear_compile_cache()
    with ck._LOCK:
        ck._CACHE.clear()
    try:
        ck._get_res_ln(device, 1152, True, True, 1e-6)
        ck._get_radio_qkv_split(device, True)
        ck._get_radio_qkv_split(device, False)
        ck._get_radio_attn_unpad72(device)
        ck._get_gelu_exact_mxfp8(device, 4304, 4352)
        ck._get_radio_neck_finalize(device)

        objs = sorted(cache_dir.rglob("*.o"))
        assert len(objs) == 6, f"expected 6 compiled cubins, got {len(objs)}"
        audits = [_audit_obj_sass(cuobjdump, obj, tmp_path / "sass") for obj in objs]
        for audit in audits:
            assert audit["stack"] == 0, audit
            assert audit["stg_ef"] == 0, audit
            assert int(audit["ldg128_ef"]) >= 1, audit
        assert sum(int(audit["ldg128_ef"]) for audit in audits) >= 10, audits
    finally:
        clear_compile_cache()
        with ck._LOCK:
            ck._CACHE.clear()

    # Stream-synchronized CUDA Graph replay check across the ViT streaming wrappers.
    n = 256
    padded = 256
    gen = torch.Generator(device=device).manual_seed(77)

    res_src = torch.randn((n, 1152), dtype=torch.bfloat16, device=device, generator=gen)
    res_buf = res_src.clone()
    upd = torch.randn((n, 1152), dtype=torch.bfloat16, device=device, generator=gen)
    ln_w = torch.randn((1152,), dtype=torch.bfloat16, device=device, generator=gen)
    ln_b = torch.randn((1152,), dtype=torch.bfloat16, device=device, generator=gen)
    ln_fp8 = torch.empty((n, 1152), dtype=torch.uint8, device=device)
    ln_sr = torch.empty((n, 1152 // 32), dtype=torch.uint8, device=device)
    ln_sm = torch.empty((padded // 128, (1152 // 128) * 512), dtype=torch.uint8, device=device)

    qkv = torch.randn((n, 3456), dtype=torch.bfloat16, device=device, generator=gen)
    q_out = torch.empty((n, 16, 128), dtype=torch.uint8, device=device)
    k_out = torch.empty_like(q_out)
    v_out = torch.empty_like(q_out)
    q_bf16 = torch.empty((n, 16, 72), dtype=torch.bfloat16, device=device)
    k_bf16 = torch.empty_like(q_bf16)
    v_bf16 = torch.empty_like(q_bf16)

    inp = torch.randn((n, 4352), dtype=torch.bfloat16, device=device, generator=gen)
    bias = torch.randn((4352,), dtype=torch.bfloat16, device=device, generator=gen)
    out_fp8 = torch.empty((n, 4352), dtype=torch.uint8, device=device)
    scale_rows = torch.empty((n, 4352 // 32), dtype=torch.uint8, device=device)
    scale_mma = torch.empty((padded // 128, (4352 // 128) * 512), dtype=torch.uint8, device=device)

    feats = torch.randn((n, 1024), dtype=torch.bfloat16, device=device, generator=gen)
    summary = torch.randn((1, 1024), dtype=torch.bfloat16, device=device, generator=gen)
    nf_t = torch.tensor([n], dtype=torch.int32, device=device)
    neck_out = torch.empty((n, 1024), dtype=torch.bfloat16, device=device)

    def _run_all() -> None:
        ck.cute_res_layernorm_mxfp8(res_buf, upd, ln_w, ln_b, ln_fp8, ln_sr, ln_sm, 1e-6)
        ck.cute_radio_qkv_split_fp8_pad128(qkv, q_out, k_out, v_out)
        ck.cute_radio_qkv_split(qkv, q_bf16, k_bf16, v_bf16)
        ck.cute_gelu_exact_mxfp8(inp, bias, out_fp8, scale_rows, scale_mma, real_dim=4304)
        ck.cute_radio_neck_finalize(feats, summary, nf_t, neck_out)

    _run_all()
    torch.cuda.synchronize(device)
    refs = (
        res_buf.clone(),
        ln_fp8.clone(),
        ln_sr.clone(),
        ln_sm.clone(),
        q_out.clone(),
        k_out.clone(),
        v_out.clone(),
        q_bf16.clone(),
        k_bf16.clone(),
        v_bf16.clone(),
        out_fp8.clone(),
        scale_rows.clone(),
        scale_mma.clone(),
        neck_out.clone(),
    )

    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        res_buf.copy_(res_src)
        _run_all()
    stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        _run_all()

    with torch.cuda.stream(stream):
        res_buf.copy_(res_src)
        for buf in (
            ln_fp8,
            ln_sr,
            ln_sm,
            q_out,
            k_out,
            v_out,
            q_bf16,
            k_bf16,
            v_bf16,
            out_fp8,
            scale_rows,
            scale_mma,
            neck_out,
        ):
            buf.zero_()
        graph.replay()
    stream.synchronize()

    outs = (
        res_buf,
        ln_fp8,
        ln_sr,
        ln_sm,
        q_out,
        k_out,
        v_out,
        q_bf16,
        k_bf16,
        v_bf16,
        out_fp8,
        scale_rows,
        scale_mma,
        neck_out,
    )
    for out_t, ref_t in zip(outs, refs, strict=True):
        assert torch.equal(out_t, ref_t)
