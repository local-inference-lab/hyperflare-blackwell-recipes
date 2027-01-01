# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU/C++ conformance tests and SM121 GPU parity gates for FITQ 2.0 MoE."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

FITQ_FIXTURE_ROOT = Path(__file__).resolve().parent / "fixtures" / "fitq2"
CSRC_DIR = REPO_ROOT / "hyperflare_recipes" / "components" / "fitq2_moe_kernel" / "csrc"


def _load_module_direct(mod_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


# Load fitq2_moe_kernel and fitq2 directly so CPU tests run even when optional GPU deps (torch/ignition) are absent.
fitq2_kernel_mod = _load_module_direct(
    "hyperflare_recipes.components.fitq2_moe_kernel",
    REPO_ROOT / "hyperflare_recipes" / "components" / "fitq2_moe_kernel" / "__init__.py",
)
fitq2_mod = _load_module_direct(
    "hyperflare_recipes.recipes.deepseek41.fitq2",
    REPO_ROOT / "hyperflare_recipes" / "recipes" / "deepseek41" / "fitq2.py",
)

ALL_15_CODES = (
    "fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75",
    "fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6",
)


def _fwht_np(x: np.ndarray, block: int) -> np.ndarray:
    """Normalized Sylvester FWHT along last axis in FP32."""
    if block <= 1:
        return x.astype(np.float32, copy=True)
    orig_shape = x.shape
    y = x.astype(np.float32, copy=True).reshape(-1, block)
    h = 1
    while h < block:
        y = y.reshape(-1, block // (2 * h), 2, h)
        a = y[:, :, 0, :].copy()
        b = y[:, :, 1, :].copy()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        y = y.reshape(-1, block)
        h <<= 1
    y *= np.float32(1.0 / math.sqrt(block))
    return y.reshape(orig_shape)


def _apply_signs_np(x: np.ndarray, sign_words: np.ndarray) -> np.ndarray:
    n = x.shape[-1]
    idx = np.arange(n, dtype=np.uint32)
    bits = (sign_words[idx >> 5] >> (idx & 31)) & 1
    mult = np.where(bits == 1, np.float32(-1.0), np.float32(1.0))
    return (x.astype(np.float32) * mult).astype(np.float32)


def _quantize_a8_block128_np(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact normative FITQ 2.0 block-128 A8 quantization (FORMAT.md section 4)."""
    m, k = x.shape
    assert k % 128 == 0
    xb = x.astype(np.float32).reshape(m, k // 128, 128)
    amax = np.maximum(np.max(np.abs(xb), axis=-1), np.float32(1e-8))
    s_inv = np.float32(127.0) / amax
    scale = amax / np.float32(127.0)
    q = np.clip(np.rint(xb * s_inv[..., None]), -127.0, 127.0).astype(np.int8)
    sum_a = q.astype(np.int32).sum(axis=-1).astype(np.float32)
    return q.reshape(m, k), scale.astype(np.float32), sum_a


def _write_minimal_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> int:
    """Write a valid little-endian .safetensors file with 256-byte data alignment using stdlib + numpy."""
    dtype_str = {
        np.dtype("uint8"): "U8",
        np.dtype("int8"): "I8",
        np.dtype("uint32"): "U32",
        np.dtype("int32"): "I32",
        np.dtype("float32"): "F32",
    }
    header: dict[str, object] = {"__metadata__": {"format": "fitq", "version": "2.0", "tile_order": "input_major"}}
    blobs: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[name])
        raw = arr.tobytes()
        header[name] = {
            "dtype": dtype_str[arr.dtype],
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    pad = (256 - ((8 + len(hdr_bytes)) % 256)) % 256
    hdr_bytes += b" " * pad
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        for b in blobs:
            fh.write(b)
    return 8 + len(hdr_bytes)


def _sign_manifest(manifest: dict) -> bytes:
    """Populate meta.weights_sha256 and meta.signature per FORMAT.md section 1.2."""
    manifest["meta"]["weights_sha256"] = fitq2_mod.compute_v2_weights_sha256(
        manifest["meta"]["tensor_sha256"], manifest["tensors"]
    )
    manifest["meta"]["signature"] = "0" * 64
    zeroed = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")
    sig = hashlib.sha256(zeroed).hexdigest()
    manifest["meta"]["signature"] = sig
    return json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")


def _sha256_parts(parts: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for k in sorted(parts.keys()):
        h.update(np.ascontiguousarray(parts[k]).tobytes())
    return h.hexdigest()


class TestFitq2HostConformance(unittest.TestCase):
    """Pure CPU + C++20 conformance tests (0% Spark GPU load)."""

    def test_cpp_unpack_and_layout_matches_spec_0ulp(self) -> None:
        """Compile fitq2_types.cuh + fitq2_unpack.cuh with g++ -std=c++20 -Wall -Wextra -Werror
        and cross-check all 15 FITQ 2.0 codes + plain8 + 4 short rings against fitq/reader2."""
        codec_path = FITQ_FIXTURE_ROOT / "fitq_codec.py"
        self.assertTrue(codec_path.is_file(), f"vendored codec missing at {codec_path}")
        codec = _load_module_direct("fitq_reader2_codec", codec_path)

        # Build deterministic test vectors for all 15 codes (full 256-val tile) + 4 short rings + plain8.
        cases: list[tuple[int, str, int, list[int], list[int]]] = []
        for cname in ALL_15_CODES:
            spec = fitq2_mod.FITQ2_CODE_SPECS[cname]
            cc = codec.CODE_TYPES_V2[cname]
            words = [
                int.from_bytes(hashlib.sha256(f"fitq2-host:{cname}:256:{i}".encode()).digest()[:4], "little")
                for i in range(spec.W)
            ]
            # Clear unused coarse pad bits cleanly.
            n_steps = 256 // cc.V
            wc = (n_steps * cc.kS_c + 31) // 32
            cpad = 32 * wc - n_steps * cc.kS_c
            if cpad > 0:
                words[wc - 1] &= (~((1 << cpad) - 1)) & 0xFFFFFFFF
            q_ref = codec.decode_rings(np.asarray(words, dtype=np.uint32)[None, :], 256, cc)[0].tolist()
            cases.append((spec.code_id, cname, 256, words, q_ref))

        for cname, rvals in (("fq0p5", 64), ("fq0p75", 192), ("fq1", 160), ("fq5p5", 128)):
            spec = fitq2_mod.FITQ2_CODE_SPECS[cname]
            cc = codec.CODE_TYPES_V2[cname]
            n_steps = rvals // cc.V
            wc, wf = codec.ring_word_counts(n_steps, cc)
            words = [
                int.from_bytes(hashlib.sha256(f"fitq2-host:{cname}:{rvals}:{i}".encode()).digest()[:4], "little")
                for i in range(wc + wf)
            ]
            cpad = 32 * wc - n_steps * cc.kS_c
            if cpad > 0:
                words[wc - 1] &= (~((1 << cpad) - 1)) & 0xFFFFFFFF
            if cc.f_bits == 1 and (n_steps % 8) == 4:
                words[wc + wf - 1] &= 0x0F0F0F0F
            elif cc.f_bits == 3 and (n_steps % 8) == 4:
                words[wc + wf - 2] &= 0x3F3F3F3F
                words[wc + wf - 1] &= 0x3F3F3F3F
            q_ref = codec.decode_rings(np.asarray(words, dtype=np.uint32)[None, :], rvals, cc)[0].tolist()
            cases.append((spec.code_id, cname, rvals, words, q_ref))

        # plain8 16x16 tile (64 uint32 words)
        p8_bytes = np.arange(256, dtype=np.uint8)
        p8_words = p8_bytes.view(np.uint32).tolist()
        cases.append((15, "plain8", 256, p8_words, p8_bytes.tolist()))

        # Pack a reference Fitq2MatrixDesc in Python and verify C++ reads identical fields.
        ref_desc_bytes = list(
            fitq2_mod.FITQ2_DESC_STRUCT.pack(
                0x123456789ABCDEF0, 1024, 256, 64, 0.14904827, -13.5, 12, 10, 7, 7
            )
        )

        # Scratch layout parity test points
        scratch_checks = [
            (1, 5120, 1152, 384, 6, False, False),
            (1, 5120, 1152, 384, 6, False, True),
            (24, 5120, 1152, 384, 6, False, True),
            (25, 5120, 1152, 384, 6, True, False),
            (256, 5120, 1152, 384, 6, True, False),
            (4096, 5120, 2304, 384, 6, True, False),
        ]

        cpp_lines = [
            '#include <cmath>',
            '#include <cstdio>',
            '#include <cstdint>',
            '#include <cstring>',
            '#include "fitq2_types.cuh"',
            '#include "fitq2_unpack.cuh"',
            "int main() {",
            "  using namespace fitq2;",
            "  // 1. Verify Fitq2MatrixDesc ABI parity with Python struct.Struct('<QIIIffBBBB')",
            f"  static const uint8_t dbytes[32] = {{{', '.join(str(b) for b in ref_desc_bytes)}}};",
            "  Fitq2MatrixDesc desc{};",
            "  std::memcpy(&desc, dbytes, 32);",
            "  if (desc.stream_offset_u32 != 0x123456789ABCDEF0ULL) return 10;",
            "  if (desc.s_row_offset != 1024u || desc.out_signs_offset != 256u || desc.in_signs_offset != 64u) return 11;",
            "  if (std::fabs(desc.unit - 0.14904827f) > 1e-7f || desc.centre_eff != -13.5f) return 12;",
            "  if (desc.code_id != 12 || desc.rot_in_log2 != 10 || desc.rot_out_log2 != 7 || desc.flags != 7) return 13;",
        ]

        for idx, (m, h, il, e, tk, inc_p, inc_a16) in enumerate(scratch_checks):
            py_bytes = fitq2_kernel_mod.required_scratch_bytes(
                m, h, il, e, tk, include_prefill=inc_p, include_a16=inc_a16
            )
            cpp_lines.append(
                f"  if (compute_scratch_layout({m}, {h}, {il}, {e}, {tk}, "
                f"{'true' if inc_p else 'false'}, {'true' if inc_a16 else 'false'}).total_bytes != {py_bytes}ULL) "
                f"{{ std::fprintf(stderr, \"scratch mismatch at {idx}\\n\"); return {20 + idx}; }}"
            )

        for idx, (cid, cname, rvals, words, q_ref) in enumerate(cases):
            w_s = ", ".join(f"0x{w:08X}u" for w in words)
            q_s = ", ".join(str(q) for q in q_ref)
            cpp_lines += [
                "  {",
                f"    static const uint32_t ww[{len(words)}] = {{{w_s}}};",
                f"    static const uint8_t qref[{rvals}] = {{{q_s}}};",
                "    uint8_t qout[256] = {0};",
                f"    decode_ring_u8_dispatch({cid}, ww, {rvals}, qout);",
                f"    for (int i = 0; i < {rvals}; ++i) {{",
                f"      if (qout[i] != qref[i]) {{ std::fprintf(stderr, \"{cname}/{rvals} mismatch at %d: got %u want %u\\n\", i, qout[i], qref[i]); return {100 + idx}; }}",
                "    }",
            ]
            if rvals == 256:
                # Also test decode_tile_row_x4<CodeId, true> row-by-row + signed-i8 factored-centre dot equivalence!
                spec = fitq2_mod.FITQ2_CODE_SPECS[cname]
                centre = spec.centre
                centre_eff = (centre - 128.0) if spec.needs_xor80 else centre
                cpp_lines += [
                    f"    int64_t dot_u = 0, dot_s = 0, sum_a = 0;",
                    f"    for (int r = 0; r < 16; ++r) {{",
                    f"      uint32_t rx4[4] = {{0, 0, 0, 0}};",
                    f"      decode_tile_row_x4<{cid}, true>(ww, r, rx4);",
                    f"      for (int c = 0; c < 16; ++c) {{",
                    f"        int8_t qs = static_cast<int8_t>((rx4[c >> 2] >> (8 * (c & 3))) & 0xFFu);",
                    f"        int8_t av = static_cast<int8_t>(((r * 16 + c) * 7 - 29) % 61);",
                    f"        if (av == 0) av = 1;",
                    f"        sum_a += av;",
                    f"        dot_u += static_cast<int64_t>(qref[r * 16 + c]) * av;",
                    f"        dot_s += static_cast<int64_t>(qs) * av;",
                    f"      }}",
                    f"    }}",
                    f"    double ex_u = static_cast<double>(dot_u) - {centre:.1f} * static_cast<double>(sum_a);",
                    f"    double ex_s = static_cast<double>(dot_s) - ({centre_eff:.1f}) * static_cast<double>(sum_a);",
                    f"    if (std::fabs(ex_u - ex_s) > 1e-9) {{ std::fprintf(stderr, \"{cname} signed-i8 FAIL\\n\"); return {200 + idx}; }}",
                ]
            cpp_lines.append("  }")

        cpp_lines += [
            '  std::printf("CPP_UNPACK_PASS %d\\n", ' + str(len(cases)) + ");",
            "  return 0;",
            "}",
        ]

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "test_fitq2_host.cpp"
            exe = Path(td) / "test_fitq2_host"
            src.write_text("\n".join(cpp_lines) + "\n", encoding="utf-8")
            res = subprocess.run(
                [
                    "g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                    f"-I{CSRC_DIR}", str(src), "-lm", "-o", str(exe),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, f"g++ failed:\n{res.stderr}")
            run = subprocess.run([str(exe)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, f"host binary failed (rc={run.returncode}):\n{run.stderr}")
            self.assertIn(f"CPP_UNPACK_PASS {len(cases)}", run.stdout)

    def test_ptxas_spill_parser_gate(self) -> None:
        clean_log = (
            "ptxas info    : Compiling entry function '_ZN5fitq233fitq2_gate_up_swiglu_decode_kernelILb0EEE...'\n"
            "ptxas info    : Function properties for _ZN5fitq2...\n"
            "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
            "ptxas info    : Used 48 registers, 2600 bytes smem\n"
        )
        parsed = fitq2_kernel_mod.verify_zero_ptxas_spills(clean_log)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0][1:], (0, 0, 0))

        spilling_log = (
            "ptxas info    : Compiling entry function '_ZN5fitq230fitq2_down_prefill_sm121_kernelE'\n"
            "    32 bytes stack frame, 16 bytes spill stores, 16 bytes spill loads\n"
        )
        with self.assertRaises(RuntimeError):
            fitq2_kernel_mod.verify_zero_ptxas_spills(spilling_log)

    def test_normative_v2_weights_sha256_and_manifest_guards(self) -> None:
        """Verify float-free v2 weights_sha256 against FORMAT.md golden vector and manifest refusal guards."""
        u_f32 = struct.unpack(">f", bytes.fromhex("3f40bff2"))[0]
        tsha_vec = {
            "L0.in.q": "11" * 32,
            "model.layers.0.self_attn.q_proj.weight": "22" * 32,
        }
        tens_vec = {
            "L0.in.q": {
                "block": 16, "kind": "signs", "layer": 0, "n": 16,
                "parts": {"bits": "L0.in.q.signs"}, "role": "signs", "shape": [16], "shard": 0,
            },
            "model.layers.0.self_attn.q_proj.weight": {
                "code": "fq0p5", "effort": "1x", "kind": "packed", "layer": 0,
                "parts": {
                    "s_row": "model.layers.0.self_attn.q_proj.weight.s_row",
                    "streams": "model.layers.0.self_attn.q_proj.weight.streams",
                },
                "role": "attn", "rot_in": 16, "rot_out": 1, "shape": [16, 16],
                "sign_in": "L0.in.q", "tile_order": "input_major", "unit": u_f32, "shard": 1,
            },
        }
        got = fitq2_mod.compute_v2_weights_sha256(tsha_vec, tens_vec)
        self.assertEqual(got, "a8b63ca070f293f2b25ca6b06b44407eb517d11efd519e218ae1449a9db55f57")

        # Validate vendored fitq/vectors_v2 single & sharded manifests unconditionally
        for sub in ("single", "sharded"):
            mpath = FITQ_FIXTURE_ROOT / "vectors_v2" / sub / "fitq_manifest.json"
            self.assertTrue(mpath.is_file(), f"vendored manifest missing at {mpath}")
            manifest = fitq2_mod.parse_and_verify_fitq2_manifest(mpath, allow_partial=True)
            self.assertEqual(manifest["version"], 2)

        # Verify refusal of legacy v1 code, unknown required_features, tampered signature, and partial manifest
        with tempfile.TemporaryDirectory() as td:
            mpath = Path(td) / "fitq_manifest.json"
            base = {
                "format": "FITQ",
                "version": 2,
                "tile_order": "input_major",
                "meta": {
                    "snapshot": "2.0",
                    "names": {"embedding": "embed.weight", "experts": "ffn.experts", "head": "head.weight", "layers": "layers."},
                    "partial": None,
                    "a8_block_size": 128,
                    "shards": [],
                    "tensor_sha256": tsha_vec,
                },
                "tensors": tens_vec,
            }
            signed = _sign_manifest(json.loads(json.dumps(base)))
            mpath.write_bytes(signed)
            fitq2_mod.parse_and_verify_fitq2_manifest(mpath)

            # Tampered signature must fail
            mpath.write_bytes(signed.replace(b'"a8_block_size":128', b'"a8_block_size":256'))
            with self.assertRaises(ValueError):
                fitq2_mod.parse_and_verify_fitq2_manifest(mpath)

            # Partial manifest must fail unless allow_partial=True
            p_man = json.loads(json.dumps(base))
            p_man["meta"]["partial"] = {"layers": [0]}
            mpath.write_bytes(_sign_manifest(p_man))
            with self.assertRaises(ValueError):
                fitq2_mod.parse_and_verify_fitq2_manifest(mpath, allow_partial=False)
            fitq2_mod.parse_and_verify_fitq2_manifest(mpath, allow_partial=True)

            # Legacy v1 code t4 must fail
            bad_code = json.loads(json.dumps(base))
            bad_code["tensors"]["model.layers.0.self_attn.q_proj.weight"]["code"] = "t4"
            mpath.write_bytes(_sign_manifest(bad_code))
            with self.assertRaises(ValueError):
                fitq2_mod.parse_and_verify_fitq2_manifest(mpath)

            # Unknown required_features must fail
            bad_feat = json.loads(json.dumps(base))
            bad_feat["meta"]["required_features"] = ["future_quant_v9"]
            mpath.write_bytes(_sign_manifest(bad_feat))
            with self.assertRaises(ValueError):
                fitq2_mod.parse_and_verify_fitq2_manifest(mpath)

            # Missing meta.signature or meta.weights_sha256 must fail closed
            no_sig = json.loads(_sign_manifest(json.loads(json.dumps(base))).decode("ascii"))
            del no_sig["meta"]["signature"]
            mpath.write_text(json.dumps(no_sig), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "meta.signature"):
                fitq2_mod.parse_and_verify_fitq2_manifest(mpath)

            no_wsha = json.loads(json.dumps(base))
            no_wsha["meta"]["signature"] = "0" * 64
            zeroed = json.dumps(no_wsha, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
            no_wsha["meta"]["signature"] = hashlib.sha256(zeroed).hexdigest()
            mpath.write_bytes(json.dumps(no_wsha, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii"))
            with self.assertRaisesRegex(ValueError, "weights_sha256"):
                fitq2_mod.parse_and_verify_fitq2_manifest(mpath)

    def test_manifest_strict_a8_kind_and_world_size_validation(self) -> None:
        """Manifest validation must fail closed on non-128 block size, unsupported expert kinds,
        unsupported world sizes, and accept whitespace-formatted JSON signatures."""
        # Pretty-printed manifest signatures (spaces after ':') are accepted.
        manifest = {
            "format": "FITQ", "version": 2, "tile_order": "input_major",
            "meta": {
                "snapshot": "2.0", "names": {}, "partial": None, "a8_block_size": 128,
                "shards": [], "tensor_sha256": {}, "weights_sha256": "",
                "signature": "0" * 64,
            },
            "tensors": {},
        }
        manifest["meta"]["weights_sha256"] = fitq2_mod.compute_v2_weights_sha256({}, {})
        pretty_zero = json.dumps(manifest, indent=2, sort_keys=True).encode("ascii")
        sig = hashlib.sha256(pretty_zero).hexdigest()
        manifest["meta"]["signature"] = sig
        pretty_signed = json.dumps(manifest, indent=2, sort_keys=True).encode("ascii")
        with tempfile.TemporaryDirectory() as td:
            mpath = Path(td) / "fitq_manifest.json"
            mpath.write_bytes(pretty_signed)
            parsed = fitq2_mod.parse_and_verify_fitq2_manifest(mpath)
            self.assertEqual(parsed["meta"]["signature"], sig)

            # a8_block_size != 128 (including explicit null) must be rejected (kernels hardcode 128).
            for bad_value in (64, None):
                bad_bs = json.loads(json.dumps(manifest))
                bad_bs["meta"]["a8_block_size"] = bad_value
                mpath.write_bytes(_sign_manifest(bad_bs))
                with self.assertRaisesRegex(ValueError, "a8_block_size=128"):
                    fitq2_mod.parse_and_verify_fitq2_manifest(mpath)

            # resolve_fitq2_source fails closed for an unsupported world size when a sidecar exists.
            sidecar = Path(td) / "fitq2_experts"
            sidecar.mkdir()
            (sidecar / "fitq_manifest.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "world_size"):
                fitq2_mod.resolve_fitq2_source(Path(td), world_size=4)

        # Routed-expert kind validation raises ValueError instead of KeyError.
        with self.assertRaisesRegex(ValueError, "unsupported kind"):
            fitq2_mod._fitq2_routed_export_spec({"kind": "int8row"}, "layer.0.gate_up")
        with self.assertRaisesRegex(ValueError, "illegal code"):
            fitq2_mod._fitq2_routed_export_spec({"kind": "packed", "code": "t4"}, "layer.0.gate_up")
        self.assertEqual(fitq2_mod._fitq2_routed_export_spec({"kind": "plain8"}, "x").W, 64)
        self.assertEqual(fitq2_mod._fitq2_routed_export_spec({"kind": "packed", "code": "fq1"}, "x").W, 8)

    def test_resolve_fitq2_source_allows_omitted_unused_shards(self) -> None:
        """Routed-expert-only sidecars omit unused shards (e.g. Engram/MTP/vision) while keeping
        manifest signature verification and failing if a referenced expert or sign shard is absent."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "fitq2_experts"
            root.mkdir()
            (root / "experts-00001.safetensors").write_bytes(b"stub-experts")
            (root / "signs-00002.safetensors").write_bytes(b"stub-signs")
            # Intentionally omit engram-00003.safetensors on disk.
            tensors = {
                "L0.in.gu": {
                    "block": 128, "kind": "signs", "layer": 0, "n": 256,
                    "parts": {"bits": "L0.in.gu.signs"}, "role": "signs", "shape": [256], "shard": 1,
                },
                "layers.0.ffn.experts.0.gate_up": {
                    "code": "fq3", "kind": "packed", "layer": 0, "rot_in": 128, "rot_out": 1,
                    "shape": [512, 256], "sign_in": "L0.in.gu", "unit": 1.0, "shard": 0,
                    "parts": {"s_row": "gu.s_row", "streams": "gu.streams"},
                },
                "layers.0.ffn.experts.0.down": {
                    "code": "fq3", "kind": "packed", "layer": 0, "rot_in": 1, "rot_out": 1,
                    "shape": [256, 256], "unit": 1.0, "shard": 0,
                    "parts": {"s_row": "dn.s_row", "streams": "dn.streams"},
                },
                "layers.0.engram.embed.weight": {
                    "kind": "exact", "layer": 0, "shape": [16, 16], "shard": 2,
                    "parts": {"weight": "engram.w"},
                },
            }
            manifest = {
                "format": "FITQ",
                "version": 2,
                "tile_order": "input_major",
                "meta": {
                    "snapshot": "2.0",
                    "names": {"embedding": "embed.weight", "experts": "ffn.experts", "head": "head.weight", "layers": "layers."},
                    "partial": {"layers": [0]},
                    "num_experts": 1,
                    "a8_block_size": 128,
                    "shards": [
                        {"file": "experts-00001.safetensors"},
                        {"file": "signs-00002.safetensors"},
                        {"file": "engram-00003.safetensors"},
                    ],
                    "tensor_sha256": {k: "00" * 32 for k in tensors},
                },
                "tensors": tensors,
            }
            mpath = root / "fitq_manifest.json"
            mpath.write_bytes(_sign_manifest(manifest))
            src = fitq2_mod.resolve_fitq2_source(Path(td), world_size=1, num_layers=1, num_experts=1, allow_partial=True)
            self.assertIsNotNone(src)
            assert src is not None
            self.assertEqual(src.layers, (0,))

            # Missing referenced sign_in shard must still fail.
            (root / "signs-00002.safetensors").unlink()
            with self.assertRaises(FileNotFoundError):
                fitq2_mod.resolve_fitq2_source(Path(td), world_size=1, num_layers=1, num_experts=1, allow_partial=True)

    def test_tp1_vs_tp2_slicing_and_linearity_proof(self) -> None:
        """Synthesize a mixed-code FITQ 2.0 checkpoint (fq1p75, fq3, fq5, plain8), pack for TP=1 and TP=2,
        and verify TP=1 output == (TP=2 rank0 + TP=2 rank1) within < 1e-5."""
        codec_path = FITQ_FIXTURE_ROOT / "fitq_codec.py"
        self.assertTrue(codec_path.is_file(), f"vendored codec missing at {codec_path}")
        codec = _load_module_direct("fitq_reader2_codec_tp", codec_path)

        rng = np.random.default_rng(20261225)
        H = 256
        I_global = 256
        E = 4
        codes = ("fq1p75", "fq3", "fq5", "plain8")
        rot_in_gu = 128

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "fitq2_experts"
            root.mkdir()
            st_tensors: dict[str, np.ndarray] = {}
            manifest_tensors: dict[str, dict] = {}
            tensor_sha: dict[str, str] = {}

            # Shared gate_up input sign vector
            gu_in_key = "L0.in.ffn.experts.gate_up"
            gu_in_bits = rng.integers(0, 1 << 32, size=(H // 32,), dtype=np.uint32)
            st_tensors[f"{gu_in_key}.signs"] = gu_in_bits
            tensor_sha[gu_in_key] = _sha256_parts({"bits": gu_in_bits})
            manifest_tensors[gu_in_key] = {
                "block": rot_in_gu, "kind": "signs", "layer": 0, "n": H,
                "parts": {"bits": f"{gu_in_key}.signs"}, "role": "signs", "shape": [H], "shard": 0,
            }

            for e, cname in enumerate(codes):
                spec = fitq2_mod.FITQ2_CODE_SPECS[cname]
                # gate_up: [2*I_global, H] -> tiles [H/16, 2*I_global/16, W]
                gu_name = f"layers.0.ffn.experts.{e}.gate_up"
                gu_s_row = rng.uniform(0.01, 0.04, size=(2 * I_global,)).astype(np.float32)
                gu_out_signs = rng.integers(0, 1 << 32, size=(2 * I_global // 32,), dtype=np.uint32)
                st_tensors[f"{gu_name}.s_row"] = gu_s_row
                st_tensors[f"{gu_name}.out_signs"] = gu_out_signs

                if cname == "plain8":
                    gu_u8 = rng.integers(0, 256, size=(2 * I_global, H), dtype=np.uint8)
                    st_tensors[f"{gu_name}.q"] = gu_u8
                    tensor_sha[gu_name] = _sha256_parts({"out_signs": gu_out_signs, "s_row": gu_s_row, "u8": gu_u8})
                    manifest_tensors[gu_name] = {
                        "kind": "plain8", "layer": 0,
                        "parts": {"out_signs": f"{gu_name}.out_signs", "s_row": f"{gu_name}.s_row", "u8": f"{gu_name}.q"},
                        "role": "experts", "rot_in": rot_in_gu, "rot_out": 128,
                        "shape": [2 * I_global, H], "shard": 0, "sign_in": gu_in_key,
                    }
                else:
                    gu_streams = rng.integers(0, 1 << 32, size=(H // 16, (2 * I_global) // 16, spec.W), dtype=np.uint32)
                    st_tensors[f"{gu_name}.streams"] = gu_streams
                    tensor_sha[gu_name] = _sha256_parts({"out_signs": gu_out_signs, "s_row": gu_s_row, "streams": gu_streams})
                    manifest_tensors[gu_name] = {
                        "code": cname, "effort": "1x", "kind": "packed", "layer": 0,
                        "parts": {"out_signs": f"{gu_name}.out_signs", "s_row": f"{gu_name}.s_row", "streams": f"{gu_name}.streams"},
                        "role": "experts", "rot_in": rot_in_gu, "rot_out": 128,
                        "shape": [2 * I_global, H], "shard": 0, "sign_in": gu_in_key,
                        "tile_order": "input_major", "unit": struct.unpack("<f", struct.pack("<I", codec.CODE_TYPES_V2[cname].unit_hex))[0],
                    }

                # down input signs
                dn_in_key = f"L0.in.ffn.experts.{e}.down"
                dn_in_bits = rng.integers(0, 1 << 32, size=(I_global // 32,), dtype=np.uint32)
                st_tensors[f"{dn_in_key}.signs"] = dn_in_bits
                tensor_sha[dn_in_key] = _sha256_parts({"bits": dn_in_bits})
                manifest_tensors[dn_in_key] = {
                    "block": 128, "kind": "signs", "layer": 0, "n": I_global,
                    "parts": {"bits": f"{dn_in_key}.signs"}, "role": "signs", "shape": [I_global], "shard": 0,
                }

                # down: [H, I_global] -> tiles [I_global/16, H/16, W]
                dn_name = f"layers.0.ffn.experts.{e}.down"
                dn_s_row = rng.uniform(0.01, 0.04, size=(H,)).astype(np.float32)
                dn_out_signs = rng.integers(0, 1 << 32, size=(H // 32,), dtype=np.uint32)
                st_tensors[f"{dn_name}.s_row"] = dn_s_row
                st_tensors[f"{dn_name}.out_signs"] = dn_out_signs

                if cname == "plain8":
                    dn_u8 = rng.integers(0, 256, size=(H, I_global), dtype=np.uint8)
                    st_tensors[f"{dn_name}.q"] = dn_u8
                    tensor_sha[dn_name] = _sha256_parts({"out_signs": dn_out_signs, "s_row": dn_s_row, "u8": dn_u8})
                    manifest_tensors[dn_name] = {
                        "kind": "plain8", "layer": 0,
                        "parts": {"out_signs": f"{dn_name}.out_signs", "s_row": f"{dn_name}.s_row", "u8": f"{dn_name}.q"},
                        "role": "experts", "rot_in": 128, "rot_out": 128,
                        "shape": [H, I_global], "shard": 0, "sign_in": dn_in_key,
                    }
                else:
                    dn_streams = rng.integers(0, 1 << 32, size=(I_global // 16, H // 16, spec.W), dtype=np.uint32)
                    st_tensors[f"{dn_name}.streams"] = dn_streams
                    tensor_sha[dn_name] = _sha256_parts({"out_signs": dn_out_signs, "s_row": dn_s_row, "streams": dn_streams})
                    manifest_tensors[dn_name] = {
                        "code": cname, "effort": "1x", "kind": "packed", "layer": 0,
                        "parts": {"out_signs": f"{dn_name}.out_signs", "s_row": f"{dn_name}.s_row", "streams": f"{dn_name}.streams"},
                        "role": "experts", "rot_in": 128, "rot_out": 128,
                        "shape": [H, I_global], "shard": 0, "sign_in": dn_in_key,
                        "tile_order": "input_major", "unit": struct.unpack("<f", struct.pack("<I", codec.CODE_TYPES_V2[cname].unit_hex))[0],
                    }

            shard_path = root / "model.safetensors"
            data_off = _write_minimal_safetensors(shard_path, st_tensors)
            manifest = {
                "format": "FITQ",
                "version": 2,
                "tile_order": "input_major",
                "meta": {
                    "snapshot": "2.0",
                    "names": {"embedding": "embed.weight", "experts": "ffn.experts", "head": "head.weight", "layers": "layers."},
                    "num_experts": E,
                    "partial": {"layers": [0]},
                    "a8_block_size": 128,
                    "shards": [{"file": "model.safetensors", "bytes": shard_path.stat().st_size, "data_offset": data_off}],
                    "tensor_sha256": tensor_sha,
                },
                "tensors": manifest_tensors,
            }
            (root / "fitq_manifest.json").write_bytes(_sign_manifest(manifest))

            src_tp1 = fitq2_mod.resolve_fitq2_source(Path(td), world_size=1, num_experts=E, allow_partial=True)
            src_tp2 = fitq2_mod.resolve_fitq2_source(Path(td), world_size=2, num_experts=E, allow_partial=True)
            assert src_tp1 is not None and src_tp2 is not None

            slabs_tp1 = fitq2_mod.pack_fitq2_layer_numpy(
                src_tp1, layer=0, rank=0, world_size=1, hidden_size=H, global_intermediate_size=I_global, num_experts=E
            )
            slabs_r0 = fitq2_mod.pack_fitq2_layer_numpy(
                src_tp2, layer=0, rank=0, world_size=2, hidden_size=H, global_intermediate_size=I_global, num_experts=E
            )
            slabs_r1 = fitq2_mod.pack_fitq2_layer_numpy(
                src_tp2, layer=0, rank=1, world_size=2, hidden_size=H, global_intermediate_size=I_global, num_experts=E
            )

            # Verify every stream slab offset is 64-u32 (256-byte) aligned.
            for sl in (slabs_tp1, slabs_r0, slabs_r1):
                for idx in range(E * 2):
                    off_u32 = fitq2_mod.FITQ2_DESC_STRUCT.unpack(sl.descs[idx].tobytes())[0]
                    self.assertEqual(off_u32 % 64, 0)

            # Run exact reference FITQ 2.0 MoE math on packed slabs for TP=1 vs TP=2 (rank0 + rank1).
            code_id_to_name = {v.code_id: k for k, v in fitq2_mod.FITQ2_CODE_SPECS.items()}

            def _eval_packed_slabs(sl: fitq2_mod.Fitq2LayerSlabsNumpy, x: np.ndarray, topk_ids: np.ndarray, topk_w: np.ndarray) -> np.ndarray:
                m = x.shape[0]
                in_signs = sl.signs_slab[sl.gate_up_in_signs_offset : sl.gate_up_in_signs_offset + H // 32]
                x_rot = _fwht_np(_apply_signs_np(x, in_signs), 1 << sl.gate_up_rot_in_log2)
                a_i8, a_sc, a_sum = _quantize_a8_block128_np(x_rot)
                c_term = (a_sc * a_sum).sum(axis=-1)
                out = np.zeros((m, H), dtype=np.float32)

                def _decode_mat(desc_row: np.ndarray, rows: int, cols: int) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, float, float, int]:
                    st_off, sr_off, os_off, is_off, unit, c_eff, cid, _ri, ro_l2, flags = fitq2_mod.FITQ2_DESC_STRUCT.unpack(desc_row.tobytes())
                    cname_d = code_id_to_name[cid]
                    W = fitq2_mod.FITQ2_CODE_SPECS[cname_d].W
                    kt_n, nt_n = cols // 16, rows // 16
                    raw = sl.stream_slab[st_off : st_off + kt_n * nt_n * W].reshape(kt_n, nt_n, W)
                    q_mat = np.empty((rows, cols), dtype=np.int8)
                    for kt in range(kt_n):
                        for nt in range(nt_n):
                            tw = raw[kt, nt]
                            if cid == 15:
                                tile_u8 = tw.view(np.uint8)
                            else:
                                tile_u8 = codec.decode_rings(tw[None, :], 256, codec.CODE_TYPES_V2[cname_d])[0]
                            if flags & fitq2_mod.FLAG_SIGNED_XOR80:
                                tile_s8 = (tile_u8 ^ np.uint8(0x80)).view(np.int8)
                            else:
                                tile_s8 = tile_u8.astype(np.int8)
                            q_mat[nt * 16 : (nt + 1) * 16, kt * 16 : (kt + 1) * 16] = tile_s8.reshape(16, 16)
                    s_row = sl.s_row_slab[sr_off : sr_off + rows]
                    os_vec = sl.signs_slab[os_off : os_off + rows // 32] if (flags & fitq2_mod.FLAG_HAS_OUT_SIGNS) else None
                    return q_mat, s_row, os_vec, unit, c_eff, ro_l2

                def _dot_a8(q_mat: np.ndarray, ai8: np.ndarray, asc: np.ndarray) -> np.ndarray:
                    # [N, K/128, 128] x [K/128, 128] -> [N]
                    nb = ai8.shape[0] // 128
                    qb = q_mat.reshape(q_mat.shape[0], nb, 128).astype(np.int32)
                    ab = ai8.reshape(nb, 128).astype(np.int32)
                    dots = np.einsum("nbk,bk->nb", qb, ab, dtype=np.int64).astype(np.float32)
                    return (dots * asc[None, :]).sum(axis=-1)

                il = sl.local_intermediate_size
                for mi in range(m):
                    for ki in range(topk_ids.shape[1]):
                        eid = int(topk_ids[mi, ki])
                        rw = float(topk_w[mi, ki])
                        q_gu, sr_gu, os_gu, u_gu, ce_gu, ro_gu = _decode_mat(sl.descs[2 * eid + 0], 2 * il, H)
                        y_gu = sr_gu * u_gu * (_dot_a8(q_gu, a_i8[mi], a_sc[mi]) - ce_gu * c_term[mi])
                        if ro_gu == 7:
                            y_gu = _fwht_np(y_gu, 128)
                            if os_gu is not None:
                                y_gu = _apply_signs_np(y_gu, os_gu)
                        g = np.minimum(y_gu[:il], np.float32(10.0))
                        u = np.clip(y_gu[il:], np.float32(-10.0), np.float32(10.0))
                        eg_neg = np.exp(-np.abs(g))
                        sig = np.where(g >= 0, 1.0 / (1.0 + eg_neg), eg_neg / (1.0 + eg_neg))
                        h_mid = (g * sig * u).astype(np.float32)

                        _, _, _, dn_is_off, _, _, _, dn_ri_l2, _, dn_flags = fitq2_mod.FITQ2_DESC_STRUCT.unpack(
                            sl.descs[2 * eid + 1].tobytes()
                        )
                        if dn_ri_l2 == 7:
                            if dn_flags & fitq2_mod.FLAG_HAS_IN_SIGNS:
                                h_mid = _apply_signs_np(h_mid, sl.signs_slab[dn_is_off : dn_is_off + il // 32])
                            h_mid = _fwht_np(h_mid, 128)
                        mi8, msc, msum = _quantize_a8_block128_np(h_mid[None, :])
                        ct_dn = float((msc[0] * msum[0]).sum())

                        q_dn, sr_dn, os_dn, u_dn, ce_dn, ro_dn = _decode_mat(sl.descs[2 * eid + 1], H, il)
                        y_dn = sr_dn * u_dn * (_dot_a8(q_dn, mi8[0], msc[0]) - ce_dn * ct_dn)
                        if ro_dn == 7:
                            y_dn = _fwht_np(y_dn, 128)
                            if os_dn is not None:
                                y_dn = _apply_signs_np(y_dn, os_dn)
                        out[mi] += rw * y_dn
                return out

            x_test = rng.normal(0.0, 0.5, size=(3, H)).astype(np.float32)
            topk_ids = np.array([[0, 1, 2], [1, 2, 3], [0, 3, 2]], dtype=np.int32)
            topk_w = np.array([[0.6, 0.5, 0.4], [0.7, 0.5, 0.3], [0.5, 0.5, 0.5]], dtype=np.float32)

            y_tp1 = _eval_packed_slabs(slabs_tp1, x_test, topk_ids, topk_w)
            y_r0 = _eval_packed_slabs(slabs_r0, x_test, topk_ids, topk_w)
            y_r1 = _eval_packed_slabs(slabs_r1, x_test, topk_ids, topk_w)
            y_tp2 = y_r0 + y_r1
            max_diff = float(np.max(np.abs(y_tp1 - y_tp2)))
            max_rel = max_diff / max(float(np.max(np.abs(y_tp1))), 1e-6)
            self.assertLess(max_rel, 1e-5, f"TP=1 vs TP=2 AllReduce relative mismatch: max_rel={max_rel} (abs={max_diff})")
            self.assertLess(max_diff, 1e-3, f"TP=1 vs TP=2 AllReduce abs mismatch: max_diff={max_diff}")

            # Verify 1-bit corruption in safetensors is caught by verify_sha256=True.
            raw_shard = bytearray(shard_path.read_bytes())
            raw_shard[-17] ^= 0x01
            shard_path.write_bytes(bytes(raw_shard))
            with self.assertRaises(ValueError):
                fitq2_mod.pack_fitq2_layer_numpy(
                    src_tp2, layer=0, rank=0, world_size=2,
                    hidden_size=H, global_intermediate_size=I_global, num_experts=E, verify_sha256=True,
                )


def _cuda_tests_enabled() -> bool:
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1":
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


@unittest.skipUnless(_cuda_tests_enabled(), "GPU parity gates require CUDA and FLARE_RUN_CUDA_TESTS=1")
class TestFitq2Sm121CudaParity(unittest.TestCase):
    """SM121 GPU compile (0-spill gate), 15-code parity, decode/prefill & TP=2 exactness."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._cache_dir = tempfile.TemporaryDirectory()
        fitq2_kernel_mod.initialize(Path(cls._cache_dir.name))

    @classmethod
    def tearDownClass(cls) -> None:
        cls._cache_dir.cleanup()

    def test_real_nvcc_zero_ptxas_spills(self) -> None:
        """Compile all three CUDA translation units with --ptxas-options=-v and enforce 0 B spills."""
        import shutil
        import torch

        from torch.utils.cpp_extension import include_paths

        nvcc = shutil.which("nvcc")
        if nvcc is None:
            self.skipTest("nvcc not found on PATH")
        major, minor = torch.cuda.get_device_capability()
        arch_suffix = "a" if (major, minor) in ((9, 0), (10, 0), (12, 0), (12, 1)) else ""
        gencode = f"-gencode=arch=compute_{major}{minor}{arch_suffix},code=sm_{major}{minor}{arch_suffix}"
        torch_includes = [f"-I{inc}" for inc in include_paths()]
        with tempfile.TemporaryDirectory() as td:
            logs: list[str] = []
            for cu_name in ("fitq2_fwht_act.cu", "fitq2_decode_sm121.cu", "fitq2_prefill_sm121.cu"):
                res = subprocess.run(
                    [
                        nvcc, "-c", "-O3", "-std=c++20", "-lineinfo",
                        "--ptxas-options=-v", "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",
                        gencode, f"-I{CSRC_DIR}", *torch_includes, str(CSRC_DIR / cu_name),
                        "-o", str(Path(td) / f"{cu_name}.o"),
                    ],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(res.returncode, 0, f"nvcc failed on {cu_name}:\n{res.stderr}")
                logs.append(res.stdout + "\n" + res.stderr)
            parsed = fitq2_kernel_mod.verify_zero_ptxas_spills("\n".join(logs))
            self.assertGreater(len(parsed), 0, "expected ptxas kernel spill entries from nvcc --ptxas-options=-v")

    def test_compile_zero_spill_and_15_code_unpack_gpu(self) -> None:
        import torch

        codec = _load_module_direct("fitq_reader2_codec_gpu", FITQ_FIXTURE_ROOT / "fitq_codec.py")
        for cname in ALL_15_CODES:
            spec = fitq2_mod.FITQ2_CODE_SPECS[cname]
            cc = codec.CODE_TYPES_V2[cname]
            n_steps = 256 // cc.V
            wc = (n_steps * cc.kS_c + 31) // 32
            words = [
                int.from_bytes(hashlib.sha256(f"fitq2-gpu:{cname}:{i}".encode()).digest()[:4], "little")
                for i in range(spec.W)
            ]
            cpad = 32 * wc - n_steps * cc.kS_c
            if cpad > 0:
                words[wc - 1] &= (~((1 << cpad) - 1)) & 0xFFFFFFFF
            q_ref = codec.decode_rings(np.asarray(words, dtype=np.uint32)[None, :], 256, cc)[0]
            w_dev = torch.from_numpy(np.asarray(words, dtype=np.uint32).view(np.int32)).cuda()
            out_dev = torch.empty((256,), dtype=torch.uint8, device="cuda")
            torch.ops.flare.fitq2_unpack_tile(w_dev, spec.code_id, out_dev)
            torch.cuda.synchronize()
            np.testing.assert_array_equal(out_dev.cpu().numpy(), q_ref)

    def test_gpu_decode_prefill_tp2_and_cuda_graph_parity(self) -> None:
        """Gate 2 + Gate 3 on GPU: decode (A8 & A16), prefill Tensor Core MMA, TP=1 vs TP=2, CUDA graph replay."""
        import torch

        codec = _load_module_direct("fitq_reader2_codec_gpu_e2e", FITQ_FIXTURE_ROOT / "fitq_codec.py")
        rng = np.random.default_rng(20261226)
        H, I_global, E, top_k = 256, 256, 4, 2
        codes = ("fq1p75", "fq3", "fq5", "plain8")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "fitq2_experts"
            root.mkdir()
            st_tensors: dict[str, np.ndarray] = {}
            manifest_tensors: dict[str, dict] = {}
            tensor_sha: dict[str, str] = {}
            gu_in_key = "L0.in.ffn.experts.gate_up"
            gu_in_bits = rng.integers(0, 1 << 32, size=(H // 32,), dtype=np.uint32)
            st_tensors[f"{gu_in_key}.signs"] = gu_in_bits
            tensor_sha[gu_in_key] = _sha256_parts({"bits": gu_in_bits})
            manifest_tensors[gu_in_key] = {
                "block": 128, "kind": "signs", "layer": 0, "n": H,
                "parts": {"bits": f"{gu_in_key}.signs"}, "role": "signs", "shape": [H], "shard": 0,
            }
            for e, cname in enumerate(codes):
                spec = fitq2_mod.FITQ2_CODE_SPECS[cname]
                s_scale = (1.0 / 128.0) if cname == "plain8" else 1.0
                gu_name = f"layers.0.ffn.experts.{e}.gate_up"
                gu_s_row = (rng.uniform(0.01, 0.03, size=(2 * I_global,)) * s_scale).astype(np.float32)
                gu_out_signs = rng.integers(0, 1 << 32, size=(2 * I_global // 32,), dtype=np.uint32)
                st_tensors[f"{gu_name}.s_row"] = gu_s_row
                st_tensors[f"{gu_name}.out_signs"] = gu_out_signs
                if cname == "plain8":
                    gu_u8 = rng.integers(0, 256, size=(2 * I_global, H), dtype=np.uint8)
                    st_tensors[f"{gu_name}.q"] = gu_u8
                    tensor_sha[gu_name] = _sha256_parts({"out_signs": gu_out_signs, "s_row": gu_s_row, "u8": gu_u8})
                    manifest_tensors[gu_name] = {
                        "kind": "plain8", "layer": 0,
                        "parts": {"out_signs": f"{gu_name}.out_signs", "s_row": f"{gu_name}.s_row", "u8": f"{gu_name}.q"},
                        "role": "experts", "rot_in": 128, "rot_out": 128,
                        "shape": [2 * I_global, H], "shard": 0, "sign_in": gu_in_key,
                    }
                else:
                    gu_streams = rng.integers(0, 1 << 32, size=(H // 16, (2 * I_global) // 16, spec.W), dtype=np.uint32)
                    st_tensors[f"{gu_name}.streams"] = gu_streams
                    tensor_sha[gu_name] = _sha256_parts({"out_signs": gu_out_signs, "s_row": gu_s_row, "streams": gu_streams})
                    manifest_tensors[gu_name] = {
                        "code": cname, "effort": "1x", "kind": "packed", "layer": 0,
                        "parts": {"out_signs": f"{gu_name}.out_signs", "s_row": f"{gu_name}.s_row", "streams": f"{gu_name}.streams"},
                        "role": "experts", "rot_in": 128, "rot_out": 128,
                        "shape": [2 * I_global, H], "shard": 0, "sign_in": gu_in_key,
                        "tile_order": "input_major", "unit": struct.unpack("<f", struct.pack("<I", codec.CODE_TYPES_V2[cname].unit_hex))[0],
                    }
                dn_in_key = f"L0.in.ffn.experts.{e}.down"
                dn_in_bits = rng.integers(0, 1 << 32, size=(I_global // 32,), dtype=np.uint32)
                st_tensors[f"{dn_in_key}.signs"] = dn_in_bits
                tensor_sha[dn_in_key] = _sha256_parts({"bits": dn_in_bits})
                manifest_tensors[dn_in_key] = {
                    "block": 128, "kind": "signs", "layer": 0, "n": I_global,
                    "parts": {"bits": f"{dn_in_key}.signs"}, "role": "signs", "shape": [I_global], "shard": 0,
                }
                dn_name = f"layers.0.ffn.experts.{e}.down"
                dn_s_row = (rng.uniform(0.01, 0.03, size=(H,)) * s_scale).astype(np.float32)
                dn_out_signs = rng.integers(0, 1 << 32, size=(H // 32,), dtype=np.uint32)
                st_tensors[f"{dn_name}.s_row"] = dn_s_row
                st_tensors[f"{dn_name}.out_signs"] = dn_out_signs
                if cname == "plain8":
                    dn_u8 = rng.integers(0, 256, size=(H, I_global), dtype=np.uint8)
                    st_tensors[f"{dn_name}.q"] = dn_u8
                    tensor_sha[dn_name] = _sha256_parts({"out_signs": dn_out_signs, "s_row": dn_s_row, "u8": dn_u8})
                    manifest_tensors[dn_name] = {
                        "kind": "plain8", "layer": 0,
                        "parts": {"out_signs": f"{dn_name}.out_signs", "s_row": f"{dn_name}.s_row", "u8": f"{dn_name}.q"},
                        "role": "experts", "rot_in": 128, "rot_out": 128,
                        "shape": [H, I_global], "shard": 0, "sign_in": dn_in_key,
                    }
                else:
                    dn_streams = rng.integers(0, 1 << 32, size=(I_global // 16, H // 16, spec.W), dtype=np.uint32)
                    st_tensors[f"{dn_name}.streams"] = dn_streams
                    tensor_sha[dn_name] = _sha256_parts({"out_signs": dn_out_signs, "s_row": dn_s_row, "streams": dn_streams})
                    manifest_tensors[dn_name] = {
                        "code": cname, "effort": "1x", "kind": "packed", "layer": 0,
                        "parts": {"out_signs": f"{dn_name}.out_signs", "s_row": f"{dn_name}.s_row", "streams": f"{dn_name}.streams"},
                        "role": "experts", "rot_in": 128, "rot_out": 128,
                        "shape": [H, I_global], "shard": 0, "sign_in": dn_in_key,
                        "tile_order": "input_major", "unit": struct.unpack("<f", struct.pack("<I", codec.CODE_TYPES_V2[cname].unit_hex))[0],
                    }

            shard_path = root / "model.safetensors"
            data_off = _write_minimal_safetensors(shard_path, st_tensors)
            manifest = {
                "format": "FITQ", "version": 2, "tile_order": "input_major",
                "meta": {
                    "snapshot": "2.0",
                    "names": {"embedding": "embed.weight", "experts": "ffn.experts", "head": "head.weight", "layers": "layers."},
                    "num_experts": E, "partial": {"layers": [0]}, "a8_block_size": 128,
                    "shards": [{"file": "model.safetensors", "bytes": shard_path.stat().st_size, "data_offset": data_off}],
                    "tensor_sha256": tensor_sha,
                },
                "tensors": manifest_tensors,
            }
            (root / "fitq_manifest.json").write_bytes(_sign_manifest(manifest))

            src1 = fitq2_mod.resolve_fitq2_source(Path(td), world_size=1, num_experts=E, allow_partial=True)
            src2 = fitq2_mod.resolve_fitq2_source(Path(td), world_size=2, num_experts=E, allow_partial=True)
            assert src1 is not None and src2 is not None
            sl1 = fitq2_mod.pack_fitq2_layer_numpy(src1, layer=0, rank=0, world_size=1, hidden_size=H, global_intermediate_size=I_global, num_experts=E)
            sl2_0 = fitq2_mod.pack_fitq2_layer_numpy(src2, layer=0, rank=0, world_size=2, hidden_size=H, global_intermediate_size=I_global, num_experts=E)
            sl2_1 = fitq2_mod.pack_fitq2_layer_numpy(src2, layer=0, rank=1, world_size=2, hidden_size=H, global_intermediate_size=I_global, num_experts=E)

            def _gate_up_in_signs_view(sl, signs_d):
                if sl.gate_up_rot_in_log2 > 0 and sl.gate_up_in_signs_offset >= 0:
                    off = int(sl.gate_up_in_signs_offset)
                    return signs_d[off : off + H // 32]
                return signs_d[:0]

            def _run_gpu(sl, x_t, ids_t, w_t, *, use_a16: bool, prefill_threshold: int):
                stream_d = torch.from_numpy(sl.stream_slab.view(np.int32)).cuda()
                srow_d = torch.from_numpy(sl.s_row_slab).cuda()
                signs_d = torch.from_numpy(sl.signs_slab.view(np.int32)).cuda()
                gu_signs_d = _gate_up_in_signs_view(sl, signs_d)
                descs_d = torch.from_numpy(sl.descs).cuda()
                nbytes = fitq2_kernel_mod.required_scratch_bytes(
                    x_t.shape[0], H, sl.local_intermediate_size, E, top_k,
                    include_prefill=(x_t.shape[0] > prefill_threshold), include_a16=use_a16,
                )
                scratch_d = torch.empty((nbytes,), dtype=torch.uint8, device="cuda")
                out_d = torch.empty_like(x_t)
                torch.ops.flare.fitq2_moe_forward(
                    x_t, ids_t, w_t, stream_d, srow_d, signs_d, gu_signs_d, descs_d, scratch_d, out_d,
                    H, sl.local_intermediate_size, E,
                    sl.gate_up_rot_in_log2,
                    10.0, 1.0, use_a16, prefill_threshold,
                )
                torch.cuda.synchronize()
                return out_d

            # 1. Decode (M=1 split-K, M=2 split-K, M=4 grouped R<=4, M=16 grouped R=8, M=280 multi-tile BM=128) vs Prefill MMA
            for m_test in (1, 2, 4, 16, 280):
                x_m = torch.randn((m_test, H), dtype=torch.bfloat16, device="cuda") * 0.5
                ids_m = torch.tensor(
                    [[(i + k) % E for k in range(top_k)] for i in range(m_test)],
                    dtype=torch.int32, device="cuda",
                )
                w_m = torch.full((m_test, top_k), 0.75, dtype=torch.float32, device="cuda")
                y_dec_m = _run_gpu(sl1, x_m, ids_m, w_m, use_a16=False, prefill_threshold=1024)
                y_pre_m = _run_gpu(sl1, x_m, ids_m, w_m, use_a16=False, prefill_threshold=0)
                self.assertLess(
                    (y_dec_m - y_pre_m).abs().max().item(), 2e-2,
                    f"Decode vs Prefill mismatch at M={m_test}",
                )

            # 1b. A16 decode sanity check at M=2
            x_d = torch.randn((4, H), dtype=torch.bfloat16, device="cuda") * 0.5
            ids_d = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 0]], dtype=torch.int32, device="cuda")
            w_d = torch.tensor([[0.9, 0.6], [0.8, 0.7], [0.75, 0.75], [1.0, 0.5]], dtype=torch.float32, device="cuda")

            y_dec_tp1 = _run_gpu(sl1, x_d, ids_d, w_d, use_a16=False, prefill_threshold=96)
            y_pre_tp1 = _run_gpu(sl1, x_d, ids_d, w_d, use_a16=False, prefill_threshold=0)
            self.assertLess((y_dec_tp1 - y_pre_tp1).abs().max().item(), 2e-2)
            y_a16_tp1 = _run_gpu(sl1, x_d, ids_d, w_d, use_a16=True, prefill_threshold=96)
            self.assertLess((y_dec_tp1 - y_a16_tp1).abs().max().item(), 5e-2)

            # 2. TP=1 vs TP=2 AllReduce exactness
            y_dec_r0 = _run_gpu(sl2_0, x_d, ids_d, w_d, use_a16=False, prefill_threshold=96)
            y_dec_r1 = _run_gpu(sl2_1, x_d, ids_d, w_d, use_a16=False, prefill_threshold=96)
            self.assertLess((y_dec_tp1.float() - (y_dec_r0.float() + y_dec_r1.float())).abs().max().item(), 1e-2)

            # 3. CUDA graph capture & replay exact bit-for-bit parity vs eager (M=1 split-K and M=4 grouped)
            stream_d = torch.from_numpy(sl1.stream_slab.view(np.int32)).cuda()
            srow_d = torch.from_numpy(sl1.s_row_slab).cuda()
            signs_d = torch.from_numpy(sl1.signs_slab.view(np.int32)).cuda()
            gu_signs_d = _gate_up_in_signs_view(sl1, signs_d)
            descs_d = torch.from_numpy(sl1.descs).cuda()
            for x_g, ids_g, w_g, y_ref in (
                (x_d[:1].contiguous(), ids_d[:1].contiguous(), w_d[:1].contiguous(),
                 _run_gpu(sl1, x_d[:1].contiguous(), ids_d[:1].contiguous(), w_d[:1].contiguous(), use_a16=False, prefill_threshold=96)),
                (x_d, ids_d, w_d, y_dec_tp1),
            ):
                m_g = int(x_g.shape[0])
                nbytes = fitq2_kernel_mod.required_scratch_bytes(m_g, H, I_global, E, top_k, include_prefill=False, include_a16=False)
                scratch_d = torch.empty((nbytes,), dtype=torch.uint8, device="cuda")
                out_g = torch.empty_like(x_g)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    torch.ops.flare.fitq2_moe_forward(
                        x_g, ids_g, w_g, stream_d, srow_d, signs_d, gu_signs_d, descs_d, scratch_d, out_g,
                        H, I_global, E, sl1.gate_up_rot_in_log2,
                        10.0, 1.0, False, 96,
                    )
                g.replay()
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(out_g, y_ref), f"CUDA graph mismatch at M={m_g}")

            # 4. End-to-end production wrapper path: Fitq2PreparedExperts -> PreparedFitq2RoutedExperts -> flare::fitq2_moe_exec
            # Covers rotated layers (signs_slab_head.numel()==1 + fixed-shape gate_up_in_signs), non-empty kernel_cache,
            # functional-mode non-caching scratch, and CUDA graph capture/replay through the wrapper.
            if str(REPO_ROOT) not in sys.path:
                sys.path.insert(0, str(REPO_ROOT))
            from hyperflare_recipes.components.fitq2_experts import Fitq2PreparedExperts, PreparedFitq2RoutedExperts

            experts_wrap = Fitq2PreparedExperts(
                layer=0, rank=0, world_size=1, num_experts=E, hidden_size=H,
                local_intermediate_size=I_global, top_k=top_k, swiglu_limit=10.0,
                gate_up_rot_in_log2=sl1.gate_up_rot_in_log2,
                gate_up_in_signs_offset=sl1.gate_up_in_signs_offset,
                stream_slab=stream_d, s_row_slab=srow_d, signs_slab=signs_d, descs=descs_d,
                use_a16_decode=False, prefill_threshold=96,
                kernel_cache=self._cache_dir.name,
            )
            self.assertEqual(experts_wrap.signs_slab_head.numel(), 1)
            self.assertEqual(tuple(experts_wrap.gate_up_in_signs.shape), (H // 32,))

            # Exercise PreparedFitq2RoutedExperts directly in functional mode (matching PreparedLayer).
            prepared_wrap = PreparedFitq2RoutedExperts.__new__(PreparedFitq2RoutedExperts)
            prepared_wrap.experts = experts_wrap
            prepared_wrap.output = None
            prepared_wrap.output_source = None
            prepared_wrap.source = None
            prepared_wrap.router = None
            prepared_wrap.scratch = None
            prepared_wrap.output_layout = (tuple(x_d.shape), x_d.stride(), x_d.dtype)
            prepared_wrap.scratch_nbytes = fitq2_kernel_mod.required_scratch_bytes(
                int(x_d.shape[0]), H, I_global, E, top_k, include_prefill=False, include_a16=False,
            )
            y_wrap_eager = prepared_wrap(x_d, ids_d, w_d)
            torch.cuda.synchronize()
            self.assertIsNone(prepared_wrap.scratch, "functional mode must not cache scratch on self")
            self.assertTrue(torch.equal(y_wrap_eager, y_dec_tp1), "wrapper eager output mismatch")

            # CUDA graph capture through PreparedFitq2RoutedExperts + cached initialize() check.
            out_wrap_g = torch.empty_like(x_d)
            g_wrap = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_wrap):
                # Cached initialize() must succeed inside CUDA graph capture.
                fitq2_kernel_mod.initialize(Path(self._cache_dir.name))
                prepared_wrap(x_d, ids_d, w_d, output=out_wrap_g)
            g_wrap.replay()
            torch.cuda.synchronize()
            self.assertIsNone(prepared_wrap.scratch, "functional CUDA graph capture must not cache scratch on self")
            self.assertTrue(torch.equal(out_wrap_g, y_dec_tp1), "wrapper CUDA graph output mismatch")

            # Uncached initialize() during CUDA graph capture must fail closed.
            with tempfile.TemporaryDirectory() as cold_cache:
                g_cold = torch.cuda.CUDAGraph()
                with self.assertRaisesRegex(RuntimeError, "before CUDA graph capture"):
                    with torch.cuda.graph(g_cold):
                        fitq2_kernel_mod.initialize(Path(cold_cache))


if __name__ == "__main__":
    unittest.main(verbosity=2)
