// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#include "../../tiered_moe_kernel/csrc/arrival.cuh"
#include "../../tiered_moe_kernel/csrc/routes.cuh"
#include "decode.cuh"
#ifdef FLARE_DERIVED_SCALES
#include "derived.cuh"
#endif
#include "launch.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace trellis {
constexpr int H = 5120, I = FLARE_TRELLIS_INTERMEDIATE, E = 384, K = 6;
constexpr int GateChunks = 10, DownChunks = I / 384;
static_assert(I == 2304 || I == 1152);

FI float ph(u16 h) {
    float y;
    asm("cvt.f32.f16 %0, %1;" : "=f"(y) : "h"(h));
    return y;
}
FI float f16rt(float x) {
    u16 h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
    return ph(h);
}
FI float shx(float v, int m) {
    return __shfl_xor_sync(0xffffffffu, v, m);
}
FI float bfx(float v, float o, u32 up) {
    return up ? o - v : o + v;
}
FI void had4(float *v) {
    const float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c;
    v[1] = b + d;
    v[2] = a - c;
    v[3] = b - d;
}
constexpr float H128 = 0.088388347648f;
template <int N> FI void had128(float (*v)[4], u32 lane) { // N vectors at once, index 4 lane + j
    cfor<N>([&]<int i>() { had4(v[i]); });
    cfor<5>([&]<int k>() {
        const u32 up = (lane >> k) & 1;
        cfor<N>(
            [&]<int i>() { cfor<4>([&]<int j>() { v[i][j] = bfx(v[i][j], shx(v[i][j], 1 << k), up); }); });
    });
    cfor<N>([&]<int i>() { cfor<4>([&]<int j>() { v[i][j] *= H128; }); });
}
FI void had128b(float *v, u32 lane) { // index 64 (j >> 1) + 2 lane + (j & 1)
    cfor<2>([&]<int s>() {
        const float a = v[2 * s] + v[2 * s + 1], b = v[2 * s] - v[2 * s + 1];
        v[2 * s] = a;
        v[2 * s + 1] = b;
    });
    cfor<5>([&]<int k>() {
        const u32 up = (lane >> k) & 1;
        cfor<4>([&]<int j>() { v[j] = bfx(v[j], shx(v[j], 1 << k), up); });
    });
    cfor<2>([&]<int j>() {
        const float a = v[j] + v[2 + j], b = v[j] - v[2 + j];
        v[j] = a * H128;
        v[2 + j] = b * H128;
    });
}
FI float exp_(float x) { // Clamp before constructing the float exponent.
    x = fminf(x, 88.0f);
    const float n = rintf(x * 1.44269504088896341f);
    float r = fmaf(n, -0.693359375f, x);
    r = fmaf(n, 2.12194440e-4f, r);
    float p = 1.9875691500e-4f;
    p = fmaf(p, r, 1.3981999507e-3f);
    p = fmaf(p, r, 8.3334519073e-3f);
    p = fmaf(p, r, 4.1665795894e-2f);
    p = fmaf(p, r, 1.6666665459e-1f);
    p = fmaf(p, r, 5.0000001201e-1f);
    p = fmaf(p, r, 1.0f);
    p = fmaf(p, r, 1.0f);
    return p * __uint_as_float((u32)((int)n + 127) << 23);
}
FI u32 p2ceil(float q) {
    u32 b = __float_as_uint(q);
    if (b & 0x7FFFFF)
        b = (b + 0x800000) & 0x7F800000;
    return b;
}
FI u32 cv2(float lo, float hi) {
    u16 d;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(d) : "f"(hi), "f"(lo));
    return d;
}
FI void dq2(u32 b, float &lo, float &hi) {
    u32 h;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"((u16)b));
    lo = ph((u16)h);
    hi = ph((u16)(h >> 16));
}

// The input and hidden planes use the same 32-value permutation. Each lane
// holds natural positions 2*l, 2*l+1 in both 64-element halves.
struct Planes {
    u32 *values;
    u32 *scales;
};
template <int Width> FI void quantize(float *a, Planes out, int row, int group, int lane) {
    const int l = lane & 15;
    const int word = ((l >> 3) << 2) | ((l & 1) << 1) | (((l >> 1) ^ (l >> 3)) & 1);
    const int half = (l >> 2) & 1;
    cfor<2>([&]<int plane>() {
        auto *words = out.values + (2 * row + plane) * (Width / 4) + group * 32;
        auto *scales = reinterpret_cast<u8 *>(out.scales + (2 * row + plane) * (Width / 128) + group);
        cfor<2>([&]<int s>() {
            const int b = 2 * s + (lane >> 4);
            float &x = a[2 * s];
            float &y = a[2 * s + 1];
            float m = fmaxf(fabsf(x), fabsf(y));
            cfor<4>([&]<int i>() { m = fmaxf(m, shx(m, 1 << i)); });
            u32 e = p2ceil(m * (1.0f / 448.0f));
            float inv = __uint_as_float(0x7f000000u - e);
            u32 bits = cv2(x * inv, y * inv);
            reinterpret_cast<u16 *>(words + b * 8 + word)[half] = bits;
            if (l == 0)
                scales[b] = e >> 23;
            if constexpr (plane == 0) {
                float a0, a1;
                dq2(bits, a0, a1);
                x -= a0 * __uint_as_float(e);
                y -= a1 * __uint_as_float(e);
            }
        });
    });
}

FI void butterfly(float *a, int lane) {
    had4(a);
    cfor<5>([&]<int bit>() {
        cfor<4>([&]<int j>() { a[j] = bfx(a[j], shx(a[j], 1 << bit), (lane >> bit) & 1); });
    });
}

// The input butterfly uses one terminal divide at each rotation boundary.
// In particular, normalizing the quarters separately changes FP8 rounding.
FI void prepare_input(const __nv_bfloat16 *source, const u16 *rot, Planes out, float *tile) {
    int quarter = threadIdx.x / 32, lane = threadIdx.x % 32;
    int base = blockIdx.x * 512, local = threadIdx.x * 4;
    float x[4];
    cfor<4>([&]<int j>() { x[j] = f16rt(__bfloat162float(source[base + local + j])); });
    butterfly(x, lane);
    cfor<4>([&]<int j>() { tile[local + j] = x[j]; });
    __syncthreads();
    cfor<4>([&]<int j>() {
        float mix[4];
        cfor<4>([&]<int q>() { mix[q] = tile[q * 128 + lane * 4 + j]; });
        had4(mix);
        x[j] = __fmul_rn(__fdiv_rn(mix[quarter], 22.627416610717773f), ph(rot[base % H + local + j]));
    });
    __syncthreads();
    butterfly(x, lane);
    cfor<4>([&]<int j>() { tile[local + j] = __fdiv_rn(x[j], 11.313708305358887f); });
    __syncwarp();
    cfor<4>([&]<int j>() { x[j] = tile[128 * quarter + 2 * lane + 64 * (j >> 1) + (j & 1)]; });
    quantize<H>(x, out, base / H, (base % H) / 128 + quarter, lane);
}

__global__ void prepare(const __nv_bfloat16 *source, const u16 *rot, Planes out) {
    __shared__ float tile[512];
    prepare_input(source, rot, out, tile);
}

__global__ void collect(const int *ids, int routes, Tile *tiles) {
    collect_route(ids, routes, E, threadIdx.x, tiles);
}

// A warp shares 32 weight rows across one or two sets of four routes
// with two planes each. The gate and up streams and their scale tables use
// opposite projection order. Offset tables contain 32-bit word indices.
template <bool Down, int R, bool Arriving, bool Grouped, int Sets, class T>
FI void multiply(Planes x, const u32 *stream, const u8 *scales, i64 scale_bytes, int expert, const T &tile,
                 float *partial, u32 (*scratch)[4], int group, int chunk) {
    constexpr int inputs = Down ? I : H, outputs = Down ? H : I;
    constexpr int nt = outputs / 16, tw = TWR<R>;
    constexpr int parts = Down ? DownChunks : GateChunks;
    constexpr int chunks = Grouped ? 1 : parts;
    constexpr int slices = inputs / 128 / parts;
    const int c = 4 * group + (threadIdx.x >> 5);
    const int proj = chunk / chunks, k0 = (chunk % chunks) * slices;
    const int section = Down ? expert : 2 * expert + 1 - proj;
    const int lane = threadIdx.x & 31, r = lane & 3, t = r >> 1;
    const u32 *values[Sets];
    cfor<Sets>([&]<int s>() {
        const int row = input_plane<Down, K>(tile, lane, s);
        values[s] = x.values + row * (inputs / 4) + k0 * 32 + 4 * t + ((r & 1) ^ t);
    });
    // MMA set s takes its input scale from lane s of each quad.
    const int scale_row = input_plane<Down, K>(tile, lane, Sets == 2 ? r & 1 : 0);
    const u32 *sx = x.scales + scale_row * (inputs / 128) + k0;
    const u32 *weights = stream + ((8 * k0 + t) * nt + 2 * c) * tw;
    const Lc lc = lane_const<R>(lane);
#if FLARE_TRELLIS_INTERMEDIATE == 2304
#ifdef FLARE_DERIVED_SCALES
    using ScaleLayout = Layout<outputs, inputs / 32, Down ? E : 2 * E>;
    const Derived<ScaleLayout> table(scales, scale_bytes);
#else
    const auto table = csf<outputs, inputs / 32, Down ? E : 2 * E>(scales, scale_bytes);
#endif
    float acc[Sets][2][4] = {};
    const u64 policy = evict_first();
    constexpr int st = 2 * nt * tw;
    auto lw = [&]<int j, int h>(const u32 *pa, const u32 *pb, PrefetchRaw<R> &dst) {
        constexpr int o = 4 * (j * st + h * tw);
        if constexpr (R == 0) {
            dst.w[0] = lgw_off_l1no<Arriving, o>(pb, policy);
        } else if constexpr (R == 3) {
            const uint2 pr = lgw_off_v2_l1no<Arriving, o>(pb, policy);
            dst.w[0] = pr.x;
            dst.w[1] = pr.y;
        } else {
            dst.w[0] = lgw_off<Arriving, o>(pa, policy);
            dst.w[1] = lgw_off<Arriving, o>(pb, policy);
            dst.w[2] = lgw_off<Arriving, o + 4>(pb, policy);
        }
    };
    acquire_compiler_fence();
    auto accumulate = [&](int base) {
        const u32 *pa = weights + (base * 8 * nt) * tw + lc.oa;
        const u32 *pb = weights + (base * 8 * nt) * tw + lc.ob;
        const u32 *xv[Sets];
        cfor<Sets>([&]<int s>() { xv[s] = values[s] + 32 * base; });
        const u32 *sxp = sx + base;

        if constexpr (Sets == 2 && !Grouped) {
            // 2-slot ring buffer (12 regs instead of 24) keeps Sets==2 low-spill at 72 regs.
            u32 sw[slices];
#ifdef FLARE_DERIVED_SCALES
            const float threshold = residual_words<slices>(table, section, c, k0 + base, scratch, lane, sw);
#else
            scale_words<outputs, inputs / 32, slices>(table, section, c, k0 + base, scratch, lane, sw);
#endif
            PrefetchRaw<R> raw[2][2];
            cfor<2>([&]<int j>() { cfor<2>([&]<int h>() { lw.template operator()<j, h>(pa, pb, raw[j][h]); }); });
            u32 sxc = *sxp;
            cfor<slices>([&]<int slice>() {
                constexpr bool has_next = (slice + 1 < slices);
                const u32 sx_cur = sxc;
                if constexpr (has_next) {
                    sxp += 1;
                    sxc = *sxp;
                }
                cfor<4>([&]<int j>() {
                    constexpr int slot = j & 1;
#ifdef FLARE_DERIVED_SCALES
                    u32 pair[2][2][2];
                    cfor<2>([&]<int h>() {
                        Raw<R> full;
                        expand_raw<R>(raw[slot][h], lane, full);
                        decode16s<R>(full, lc, pair[h]);
                    });
                    if constexpr (j < 2 || has_next) {
                        cfor<2>([&]<int h>() { lw.template operator()<j + 2, h>(pa, pb, raw[slot][h]); });
                    }
                    u32 xc[Sets][2];
                    cfor<Sets>([&]<int s>() {
                        xc[s][0] = lgx_off<32 * j>(xv[s]);
                        xc[s][1] = lgx_off<32 * j + 8>(xv[s]);
                    });
                    u32 scale = sw[slice];
                    scale += u32(magnitude<R>(pair, lane) < threshold) << (8 * j);
                    cfor<2>([&]<int h>() {
                        const auto &b = pair[h];
                        cfor<Sets>([&]<int s>() {
                            mmaw<R == 3, j, h, s>(acc[s][h], b[0][0], b[1][0], b[0][1], b[1][1],
                                                  xc[s][0], xc[s][1], scale, sx_cur);
                        });
                    });
#else
                    u32 xc[Sets][2];
                    cfor<Sets>([&]<int s>() {
                        xc[s][0] = lgx_off<32 * j>(xv[s]);
                        xc[s][1] = lgx_off<32 * j + 8>(xv[s]);
                    });
                    cfor<2>([&]<int h>() {
                        Raw<R> full;
                        expand_raw<R>(raw[slot][h], lane, full);
                        u32 b[2][2];
                        decode16s<R>(full, lc, b);
                        if constexpr (j < 2 || has_next)
                            lw.template operator()<j + 2, h>(pa, pb, raw[slot][h]);
                        cfor<Sets>([&]<int s>() {
                            mmaw<R == 3, j, h, s>(acc[s][h], b[0][0], b[1][0], b[0][1], b[1][1],
                                                  xc[s][0], xc[s][1], sw[slice], sx_cur);
                        });
                    });
#endif
                });
                if constexpr (has_next) {
                    pa += 4 * st;
                    pb += 4 * st;
                    cfor<Sets>([&]<int s>() { xv[s] += 32; });
                }
            });
        } else if constexpr (Grouped) {
            u32 sw[slices];
#ifdef FLARE_DERIVED_SCALES
            const float threshold = residual_words<slices>(table, section, c, k0 + base, scratch, lane, sw);
#else
            scale_words<outputs, inputs / 32, slices>(table, section, c, k0 + base, scratch, lane, sw);
#endif
            for (int slice = 0; slice < slices; slice++) {
                Raw<R> raw[4][2];
                const u32 *p0 = weights + ((base + slice) * 8 * nt) * tw;
                cfor<4>([&]<int j>() {
                    cfor<2>([&]<int h>() {
                        const u32 *p = p0 + (j * 2 * nt + h) * tw;
                        raw[j][h].w[0] = lgw<Arriving>(p + lc.oa, policy);
                        raw[j][h].w[1] = lgw<Arriving>(p + lc.ob, policy);
                        if constexpr (R > 0)
                            raw[j][h].w[2] = lgw<Arriving>(p + lc.ob + 1, policy);
                    });
                });
                const u32 sx_cur = sx[base + slice];
                cfor<4>([&]<int j>() {
#ifdef FLARE_DERIVED_SCALES
                    u32 pair[2][2][2];
                    cfor<2>([&]<int h>() { decode16s<R>(raw[j][h], lc, pair[h]); });
                    u32 scale = sw[slice];
                    scale += u32(magnitude<R>(pair, lane) < threshold) << (8 * j);
                    cfor<2>([&]<int h>() {
                        const auto &b = pair[h];
                        cfor<Sets>([&]<int s>() {
                            const u32 *v = values[s] + 32 * (base + slice) + 8 * j;
                            mmaw<R == 3, j, h, s>(acc[s][h], b[0][0], b[1][0], b[0][1], b[1][1],
                                                  v[0], v[2], scale, sx_cur);
                        });
                    });
#else
                    cfor<2>([&]<int h>() {
                        u32 b[2][2];
                        decode16s<R>(raw[j][h], lc, b);
                        cfor<Sets>([&]<int s>() {
                            const u32 *v = values[s] + 32 * (base + slice) + 8 * j;
                            mmaw<R == 3, j, h, s>(acc[s][h], b[0][0], b[1][0], b[0][1], b[1][1],
                                                  v[0], v[2], sw[slice], sx_cur);
                        });
                    });
#endif
                });
            }
        } else {
            // 4-wide per-slice prefetch with immediate-offset lgw_off (zero cross-slice register pressure).
            u32 sw[slices];
#ifdef FLARE_DERIVED_SCALES
            const float threshold = residual_words<slices>(table, section, c, k0 + base, scratch, lane, sw);
#else
            scale_words<outputs, inputs / 32, slices>(table, section, c, k0 + base, scratch, lane, sw);
#endif
            cfor<slices>([&]<int slice>() {
                PrefetchRaw<R> raw[4][2];
                cfor<4>([&]<int j>() { cfor<2>([&]<int h>() { lw.template operator()<j, h>(pa, pb, raw[j][h]); }); });
                const u32 sx_cur = *sxp;
                cfor<4>([&]<int j>() {
#ifdef FLARE_DERIVED_SCALES
                    u32 pair[2][2][2];
                    cfor<2>([&]<int h>() {
                        Raw<R> full;
                        expand_raw<R>(raw[j][h], lane, full);
                        decode16s<R>(full, lc, pair[h]);
                    });
                    u32 xc[Sets][2];
                    cfor<Sets>([&]<int s>() {
                        xc[s][0] = lgx_off<32 * j>(xv[s]);
                        xc[s][1] = lgx_off<32 * j + 8>(xv[s]);
                    });
                    u32 scale = sw[slice];
                    scale += u32(magnitude<R>(pair, lane) < threshold) << (8 * j);
                    cfor<2>([&]<int h>() {
                        const auto &b = pair[h];
                        cfor<Sets>([&]<int s>() {
                            mmaw<R == 3, j, h, s>(acc[s][h], b[0][0], b[1][0], b[0][1], b[1][1],
                                                  xc[s][0], xc[s][1], scale, sx_cur);
                        });
                    });
#else
                    u32 xc[Sets][2];
                    cfor<Sets>([&]<int s>() {
                        xc[s][0] = lgx_off<32 * j>(xv[s]);
                        xc[s][1] = lgx_off<32 * j + 8>(xv[s]);
                    });
                    cfor<2>([&]<int h>() {
                        Raw<R> full;
                        expand_raw<R>(raw[j][h], lane, full);
                        u32 b[2][2];
                        decode16s<R>(full, lc, b);
                        cfor<Sets>([&]<int s>() {
                            mmaw<R == 3, j, h, s>(acc[s][h], b[0][0], b[1][0], b[0][1], b[1][1],
                                                  xc[s][0], xc[s][1], sw[slice], sx_cur);
                        });
                    });
#endif
                });
                if constexpr (slice + 1 < slices) {
                    pa += 4 * st;
                    pb += 4 * st;
                    sxp += 1;
                    cfor<Sets>([&]<int s>() { xv[s] += 32; });
                }
            });
        }
    };
#else
#ifdef FLARE_DERIVED_SCALES
    const Derived<Layout<outputs, inputs / 32, Down ? E : 2 * E>> table(scales, scale_bytes);
#else
    const auto table = csf < outputs, inputs / 32, Down ? E : 2 * E > (scales, scale_bytes);
#endif
    float acc[Sets][2][4] = {};
    const u64 policy = evict_first();
    auto accumulate = [&](int base) {
        u32 sw[slices];
#ifdef FLARE_DERIVED_SCALES
        const float threshold = residual_words<slices>(table, section, c, k0 + base, scratch, lane, sw);
#else
        scale_words<outputs, inputs / 32, slices>(table, section, c, k0 + base, scratch, lane, sw);
#endif
#pragma unroll
        for (int slice = 0; slice < slices; slice++) {
            Raw<R> raw[4][2];
            cfor<4>([&]<int j>() {
                cfor<2>([&]<int h>() {
                    const u32 *p = weights + (((base + slice) * 8 + 2 * j) * nt + h) * tw;
                    raw[j][h].w[0] = lgw<Arriving>(p + lc.oa, policy);
                    raw[j][h].w[1] = lgw<Arriving>(p + lc.ob, policy);
                    if constexpr (R > 0)
                        raw[j][h].w[2] = lgw<Arriving>(p + lc.ob + 1, policy);
                });
            });

            cfor<4>([&]<int j>() {
#ifdef FLARE_DERIVED_SCALES
                u32 pair[2][2][2];
                cfor<2>([&]<int h>() { decode16s<R>(raw[j][h], lc, pair[h]); });
                u32 scale = sw[0];
                // Each MMA selects only byte j. Any carry into the next byte is discarded.
                scale += u32(magnitude<R>(pair, lane) < threshold) << (8 * j);
#endif
                cfor<2>([&]<int h>() {
#ifdef FLARE_DERIVED_SCALES
                    const auto &b = pair[h];
#else
                    u32 b[2][2];
                    decode16s<R>(raw[j][h], lc, b);
                    const u32 scale = sw[0];
#endif
                    cfor<Sets>([&]<int s>() {
                        const u32 *a = values[s] + 32 * (base + slice) + 8 * j;
                        mmaw<R == 3, j, h, s>(acc[s][h], b[0][0], b[1][0], b[0][1], b[1][1],
                                              a[0], a[2], scale, sx[base + slice]);
                    });
                });
            });
            // Static indices keep the scale words in registers across the slice loop.
            cfor<slices - 1>([&]<int j>() { sw[j] = sw[j + 1]; });
        }
    };
#endif
    if constexpr (Grouped) {
        // Grouped P8 uses one FP8 plane and carries the MMA accumulator across K.
#pragma unroll 1
        for (int base = 0; base < inputs / 128; base += slices)
            accumulate(base);
    } else {
        accumulate(0);
    }
    cfor<Sets>([&]<int s>() {
        int target = tile.route[4 * s + r];
        if (target < 0)
            return;
        float *dst = partial + (target * (Down ? chunks : 2 * chunks) + chunk) * outputs + 32 * c + (lane >> 2);
        cfor<2>([&]<int h>() {
            dst[16 * h] = Grouped ? acc[s][h][0] : acc[s][h][0] + acc[s][h][1];
            dst[16 * h + 8] = Grouped ? acc[s][h][2] : acc[s][h][2] + acc[s][h][3];
        });
    });
}

#if FLARE_TRELLIS_INTERMEDIATE == 2304
template <bool Down, bool Arriving, bool Grouped = false, int MaxSets = 2, class T>
#else
template <bool Down, bool Arriving, bool Grouped = false, class T>
#endif
FI void project_tile(Planes x, const int *ids, const T *tiles, const int *rates, const i64 *bases,
                     const u32 *pool, const u8 *scales, float *partial, i64 pool_words, i64 scale_bytes,
                     const i64 *pool_bytes, int index, int routes, int group, int chunk,
                     u32 (*scratch)[32][4]) {
    const T &tile = tiles[index];
    if (tile.route[0] < 0)
        return;
    if (tile.route[0] != index)
        __trap();
    const int e = ids[index];
    if (unsigned(e) >= E)
        __trap();
    for (int j = 1; j < T::width; ++j)
        if (tile.route[j] >= routes)
            __trap();
    const i64 offset = bases[Down ? e : 2 * e + chunk / (Grouped ? 1 : GateChunks)];
    constexpr int tiles_per_projection = H * I / 256;
    const int rate = rates[e];
    const int words = rate == 0 ? 16 : rate == 1 ? 20 : rate == 2 ? 24 : 32;
    // Helios can map more pages at startup than the preparation tensor spans.
    // Standalone tensors retain their own word count.
    const i64 limit = pool_bytes ? *pool_bytes / 4 : pool_words;
    if (limit <= 0 || offset < 0 || offset % 4 || offset > limit - tiles_per_projection * words)
        __trap();
    const auto *w = pool + offset;
    auto *sh = scratch[threadIdx.x >> 5];
    auto run = [&]<int R>() {
#if FLARE_TRELLIS_INTERMEDIATE == 2304
        if constexpr (T::width == 8 && MaxSets == 2) {
            if (tile.route[4] >= 0) {
                multiply<Down, R, Arriving, Grouped, 2>(x, w, scales, scale_bytes, e, tile, partial, sh,
                                                        group, chunk);
                return;
            }
        }
        multiply<Down, R, Arriving, Grouped, 1>(x, w, scales, scale_bytes, e, tile, partial, sh, group,
                                                chunk);
#else
        if constexpr (T::width == 8) {
            if (tile.route[4] >= 0) {
                multiply<Down, R, Arriving, Grouped, 2>(x, w, scales, scale_bytes, e, tile, partial, sh, group, chunk);
                return;
            }
        }
        multiply<Down, R, Arriving, Grouped, 1>(x, w, scales, scale_bytes, e, tile, partial, sh, group, chunk);
#endif
    };
    switch (rate) {
    case 0:
        run.template operator()<0>();
        break;
    case 1:
        run.template operator()<1>();
        break;
    case 2:
        run.template operator()<2>();
        break;
    case 3:
        run.template operator()<3>();
        break;
    default:
        __trap();
    }
}

template <bool Down>
__global__ void project(Planes x, const int *ids, const Tile *tiles, const int *rates, const i64 *bases,
                        const u32 *pool, const u8 *scales, float *partial, i64 pool_words, i64 scale_bytes,
                        const i64 *pool_bytes) {
#if FLARE_TRELLIS_INTERMEDIATE == 2304
    alignas(16) __shared__ u32 scratch[4][32][4];
#else
    __shared__ u32 scratch[4][32][4];
#endif
    project_tile<Down, false>(x, ids, tiles, rates, bases, pool, scales, partial, pool_words, scale_bytes,
                              pool_bytes, blockIdx.z, gridDim.z, blockIdx.x, blockIdx.y, scratch);
}

#if FLARE_TRELLIS_INTERMEDIATE == 2304
template <int N, int Width> FI void release_lines(const float *p, const float *results) {
    if constexpr (I != 2304)
        return;
    // Eight consecutive lanes consume one 128B partial line per chunk. Discard
    // dead dirty lines from L2 only when the scratch buffer is 128B-aligned.
    if ((reinterpret_cast<uintptr_t>(p) & 127) != (threadIdx.x & 7) * 16)
        return;
    asm volatile("" :: "f"(results[0]), "f"(results[1]), "f"(results[2]), "f"(results[3]) : "memory");
    __syncwarp();
    for (int i = threadIdx.x & 7; i < N; i += 8) {
        const float *line = p - 4 * (threadIdx.x & 7) + i * Width;
        asm volatile("discard.global.L2 [%0], 128;" :: "l"(line) : "memory");
    }
}

template <int N, int Width> FI void reduce_chunks(const float *p, float *result) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    cfor<N>([&]<int i>() {
        const float4 v = *reinterpret_cast<const float4 *>(p + i * Width);
        s0 += v.x;
        s1 += v.y;
        s2 += v.z;
        s3 += v.w;
    });
    result[0] = f16rt(s0);
    result[1] = f16rt(s1);
    result[2] = f16rt(s2);
    result[3] = f16rt(s3);
}
#else
template <int N, int Width> FI void reduce_chunks(const float *p, float *result) {
    cfor<4>([&]<int j>() {
        float sum = 0;
        cfor<N>([&]<int i>() { sum += p[i * Width + j]; });
        result[j] = f16rt(sum);
    });
}
#endif

template <bool Grouped> FI float sigmoid(float g) {
    if constexpr (!Grouped)
        return 1.0f / (1.0f + exp_(-g));
    float inv;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(1.0f + expf(-g)));
    return inv;
}

// A 128-wide half of the interleaved gate/up transform contains 32
// gate, 32 up, 32 gate and 32 up outputs in that order.
template <bool Grouped = false>
FI void activate_group(const float *partial, const int *ids, const u16 *rot, Planes mid, int route, int group) {
    constexpr int chunks = Grouped ? 1 : GateChunks;
    int e = ids[route];
    if (unsigned(e) >= E)
        return;
    int lane = threadIdx.x & 31;
    int b = lane / 8, part = b % 2, col = group * 128 + b / 2 * 32 + (lane % 8) * 4;
    const u16 *scale = rot + H + e * 3 * I;
    const u16 *pre = rot + 2 * H + E * 3 * I;
    float w[2][4], a[4];
    cfor<2>([&]<int s>() {
        const float *p = partial + ((route * 2 + part) * chunks) * I + col + 64 * s;
        reduce_chunks<chunks, I>(p, w[s]);
#if FLARE_TRELLIS_INTERMEDIATE == 2304
        if constexpr (!Grouped)
            release_lines<chunks, I>(p, w[s]);
#endif
    });
    had128<2>(w, lane);
    cfor<2>([&]<int s>() { cfor<4>([&]<int j>() { w[s][j] *= ph(scale[part * I + col + 64 * s + j]); }); });
    had128<2>(w, lane);
    cfor<2>([&]<int s>() {
        cfor<4>([&]<int j>() { w[s][j] *= ph(pre[group * 256 + s * 128 + 4 * lane + j]); });
        cfor<2>([&]<int j>() {
            int idx = group * 128 + s * 64 + 2 * lane + j;
            float g = fminf(w[s][2 * j], 10.0f);
            float u = fmaxf(fminf(w[s][2 * j + 1], 10.0f), -10.0f);
            a[2 * s + j] = g * sigmoid<Grouped>(g) * u * ph(pre[2 * I + idx]);
        });
    });
    had128b(a, lane);
    cfor<4>([&]<int j>() { a[j] *= ph(scale[2 * I + group * 128 + 64 * (j >> 1) + 2 * lane + (j & 1)]); });
    had128b(a, lane);
    quantize<I>(a, mid, route, group, lane);
}

__global__ void activate(const float *partial, const int *ids, const u16 *rot, Planes mid) {
    activate_group(partial, ids, rot, mid, blockIdx.y, blockIdx.x);
}

#if FLARE_TRELLIS_INTERMEDIATE == 2304
FI void load_rot4(const u16 *p, float *dst) {
    // Contiguous views can start at any half-element offset.
    if (reinterpret_cast<uintptr_t>(p) % alignof(uint2)) {
        cfor<4>([&]<int j>() { dst[j] = ph(p[j]); });
        return;
    }
    const uint2 u = *reinterpret_cast<const uint2 *>(p);
    dst[0] = ph(u16(u.x));
    dst[1] = ph(u16(u.x >> 16));
    dst[2] = ph(u16(u.y));
    dst[3] = ph(u16(u.y >> 16));
}

FI void finish_route(const float *partial, const u16 *rot, int r, int col, float (&v)[1][4]) {
    const float *p = partial + r * DownChunks * H + col;
    reduce_chunks<DownChunks, H>(p, v[0]);
    release_lines<DownChunks, H>(p, v[0]);
    had128<1>(v, threadIdx.x & 31);
    float sc[4];
    load_rot4(rot + H + E * 3 * I + col, sc);
    cfor<4>([&]<int j>() { v[0][j] *= sc[j]; });
}
#else
FI void finish_route(const float *partial, const u16 *rot, int r, int col, float (&v)[1][4]) {
    reduce_chunks<DownChunks, H>(partial + r * DownChunks * H + col, v[0]);
    had128<1>(v, threadIdx.x & 31);
    cfor<4>([&]<int j>() { v[0][j] *= ph(rot[H + E * 3 * I + col + j]); });
}
#endif

// Preserve the resident contributions by original route, including holes.
// Only the split execution needs this intermediate.
__global__ void save_routes(const int *ids, const float *partial, const u16 *rot, float *saved) {
    int r = blockIdx.y, col = blockIdx.x * 512 + threadIdx.x * 4;
    float v[1][4] = {};
    if (unsigned(ids[r]) < E)
        finish_route(partial, rot, r, col, v);
    cfor<4>([&]<int j>() { saved[r * H + col + j] = v[0][j]; });
}

// Each group reduces its routes in original top-k order. Grouped P8 rotates
// the weighted sum of FP16 outputs and rounds each bank before the BF16 add.
template <bool Grouped = false>
FI void merge_group(const int *ids, const float *weights, const float *partial, const u16 *rot,
                    const int *resident_ids, const float *saved, __nv_bfloat16 *output,
                    int token, int block, float *tile, unsigned mask = (1u << K) - 1) {
    int q = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int col = block * 512 + threadIdx.x * 4;
    float a[1][4] = {};
#pragma unroll 1
    for (int r = token * K; r < (token + 1) * K; r++) {
        float weight = weights[r];
        if (weight == 0.0f || (Grouped && !(mask & (1u << (r - token * K)))))
            continue;
        float v[1][4];
        if constexpr (Grouped)
            reduce_chunks<1, H>(partial + r * H + col, v[0]);
        else if (unsigned(ids[r]) < E)
            finish_route(partial, rot, r, col, v);
        else if (saved && unsigned(resident_ids[r]) < E) {
            cfor<4>([&]<int j>() { v[0][j] = saved[r * H + col + j]; });
        } else
            continue;
        cfor<4>([&]<int j>() { a[0][j] = fmaf(weight, v[0][j], a[0][j]); });
    }
    had128<1>(a, lane);
    if constexpr (Grouped) {
        cfor<4>([&]<int j>() { a[0][j] = __fmul_rn(a[0][j], ph(rot[H + E * 3 * I + col + j])); });
        had128<1>(a, lane);
    }
    cfor<4>([&]<int j>() { tile[4 * threadIdx.x + j] = a[0][j]; });
    __syncthreads();

#if FLARE_TRELLIS_INTERMEDIATE == 2304
    if constexpr (!Grouped) {
        __nv_bfloat16 vals[4];
        cfor<4>([&]<int j>() {
            const float *p = tile + 4 * lane + j;
            float y = p[0] + ((q & 1) ? -p[128] : p[128]);
            y += ((q & 2) ? -p[256] : p[256]);
            y += ((q == 1 || q == 2) ? -p[384] : p[384]);
            vals[j] = __float2bfloat16_rn(y * 0.5f);
        });
        auto *dst = output + token * H + col;
        if (reinterpret_cast<uintptr_t>(dst) % alignof(uint2)) {
            cfor<4>([&]<int j>() { dst[j] = vals[j]; });
        } else {
            auto pack = [&](int j) {
                return u32(__bfloat16_as_ushort(vals[j])) | (u32(__bfloat16_as_ushort(vals[j + 1])) << 16);
            };
            *reinterpret_cast<uint2 *>(dst) = make_uint2(pack(0), pack(2));
        }
    } else {
        cfor<4>([&]<int j>() {
            const float *p = tile + 4 * lane + j;
            float y = p[0] + ((q & 1) ? -p[128] : p[128]);
            y += ((q & 2) ? -p[256] : p[256]);
            y += ((q == 1 || q == 2) ? -p[384] : p[384]);
            auto &dst = output[token * H + col + j];
            auto value = __float2bfloat16_rn(y * 0.5f);
            value = __float2bfloat16_rn(__bfloat162float(dst) + __bfloat162float(value));
            dst = value;
        });
    }
#else
    cfor<4>([&]<int j>() {
        const float *p = tile + 4 * lane + j;
        float y = p[0] + ((q & 1) ? -p[128] : p[128]);
        y += ((q & 2) ? -p[256] : p[256]);
        y += ((q == 1 || q == 2) ? -p[384] : p[384]);
        auto &dst = output[token * H + col + j];
        auto value = __float2bfloat16_rn(y * 0.5f);
        if constexpr (Grouped)
            value = __float2bfloat16_rn(__bfloat162float(dst) + __bfloat162float(value));
        dst = value;
    });
#endif
}

__global__ void merge(const int *ids, const float *weights, const float *partial, const u16 *rot,
                      const int *resident_ids, const float *saved, __nv_bfloat16 *output) {
    __shared__ float tile[512];
    merge_group(ids, weights, partial, rot, resident_ids, saved, output, blockIdx.y, blockIdx.x, tile);
}

// Full experts have six down chunks. Each tensor-parallel shard has three.
// Keep the sharded schedule and its scratch layout paired at compile time.
#if FLARE_TRELLIS_INTERMEDIATE == 2304
#include "single_pass.cuh"
#else
#include "sharded_pass.cuh"
#endif

int single_scratch_bytes(int rows, bool grouped) {
    // Down partials stay live alongside gate/up until each row's last reduction.
    if (grouped)
        return plane_bytes(rows) + rows * K * (2 * I + H) * sizeof(float) + sizeof(Schedule<true>);
    return scratch_bytes(rows) + rows * K * DownChunks * H * sizeof(float) + sizeof(Schedule<false>);
}

cudaError_t launch(Inputs input, int rows, void *scratch, void *output, bool save, cudaStream_t stream) {
    int routes = rows * K;
    auto *tiles = static_cast<Tile *>(scratch);
    auto *values = reinterpret_cast<u32 *>(tiles + routes);
    auto *scales = values + 2 * (rows * H + routes * I) / 4;
    Planes x{values, scales}, mid{values + 2 * rows * H / 4, scales + 2 * rows * H / 128};
    auto *partial = reinterpret_cast<float *>(mid.scales + 2 * routes * I / 128);
    static_assert(sizeof(Tile) == 16 && 2 * GateChunks * I >= DownChunks * H);
#if FLARE_TRELLIS_INTERMEDIATE == 2304
    static_assert(plane_bytes(1) % alignof(float4) == 0);
#endif

    auto arriving = [&]<bool Grouped>() {
        auto *pass_tiles = static_cast<PassTile *>(scratch);
        using S = Schedule<Grouped>;
        static_assert(plane_bytes(1) % alignof(S) == 0 && K * (2 * I + H) * sizeof(float) % alignof(S) == 0);
        auto *down = partial + routes * 2 * S::UpParts * I;
        auto *schedule = reinterpret_cast<S *>(down + routes * S::DownParts * H);
        auto *out = static_cast<__nv_bfloat16 *>(output);
        const int occurrence_bytes = ((rows * K + 31) / 32) * E * sizeof(unsigned);
#if FLARE_TRELLIS_INTERMEDIATE == 2304
        auto run_pass = [&](auto kernel) {
            kernel<<<input.blocks, 128, 0, stream>>>(
                input.ids, input.weights, input.pool, input.w13, input.w2, input.rates, input.up_scales,
                input.down_scales, input.rot, input.pool_bytes, input.pool_words, input.up_bytes,
                input.down_bytes, input.arrivals, routes, pass_tiles, schedule, x, mid, partial, down, out,
                input.groups);
            return cudaGetLastError();
        };
        if constexpr (!Grouped) {
            if (rows <= 4) {
                plan_inputs<false, 4><<<rows * H / 512 + 1, 128, occurrence_bytes, stream>>>(
                    static_cast<const __nv_bfloat16 *>(input.source), input.rot, input.ids, input.arrivals,
                    input.rates, routes, pass_tiles, schedule, x, out);
                if (auto err = cudaGetLastError())
                    return err;
                return run_pass(rows == 1 ? single_pass<false, true, 1, 6> : single_pass<false, true, 1, 7>);
            }
            plan_inputs<false, PassTile::width><<<rows * H / 512 + 1, 128, occurrence_bytes, stream>>>(
                static_cast<const __nv_bfloat16 *>(input.source), input.rot, input.ids, input.arrivals,
                input.rates, routes, pass_tiles, schedule, x, out);
            if (auto err = cudaGetLastError())
                return err;
            return run_pass(rows <= MaxSplitRows ? single_pass<false, true, 2, 7>
                                                 : single_pass<false, false, 2, 7>);
        } else {
            plan_inputs<true, PassTile::width><<<rows * H / 512 + 1, 128, occurrence_bytes, stream>>>(
                static_cast<const __nv_bfloat16 *>(input.source), input.rot, input.ids, input.arrivals,
                input.rates, routes, pass_tiles, schedule, x, out);
            if (auto err = cudaGetLastError())
                return err;
            return run_pass(single_pass<true, false, 2, 5>);
        }
#else
        plan_inputs<Grouped><<<rows * H / 512 + 1, 128, occurrence_bytes, stream>>>(
            static_cast<const __nv_bfloat16 *>(input.source), input.rot, input.ids, input.arrivals,
            input.rates, routes, pass_tiles, schedule, x, out);
        if (auto err = cudaGetLastError())
            return err;
        auto project = (!Grouped && rows <= MaxSplitRows)
            ? single_pass<Grouped, true>
            : single_pass<Grouped, false>;
        project<<<input.blocks, 128, 0, stream>>>(
            input.ids, input.weights, input.pool, input.w13, input.w2, input.rates, input.up_scales,
            input.down_scales, input.rot, input.pool_bytes, input.pool_words, input.up_bytes,
            input.down_bytes, input.arrivals, routes, pass_tiles, schedule, x, mid, partial, down, out, input.groups);
        return cudaGetLastError();
#endif
    };
    if (input.arrivals)
        return input.groups ? arriving.operator()<true>() : arriving.operator()<false>();

    // With concurrent offload the transfer wait has already built the second list.
    const auto *plan = static_cast<const Tile *>(input.prepared_tiles);
    if (!plan) {
        collect<<<1, K * MaxSplitRows, 0, stream>>>(input.ids, routes, tiles);
        if (auto err = cudaGetLastError())
            return err;
        plan = tiles;
    }
    prepare<<<rows * H / 512, 128, 0, stream>>>(static_cast<const __nv_bfloat16 *>(input.source), input.rot,
                                                x);
    if (auto err = cudaGetLastError())
        return err;
    project<false><<<dim3(I / 128, 2 * GateChunks, routes), 128, 0, stream>>>(
        x, input.ids, plan, input.rates, input.w13, input.pool, input.up_scales, partial, input.pool_words,
        input.up_bytes, input.pool_bytes);
    if (auto err = cudaGetLastError())
        return err;
    activate<<<dim3(I / 128, routes), 32, 0, stream>>>(partial, input.ids, input.rot, mid);
    if (auto err = cudaGetLastError())
        return err;
    project<true><<<dim3(H / 128, DownChunks, routes), 128, 0, stream>>>(
        mid, input.ids, plan, input.rates, input.w2, input.pool, input.down_scales, partial,
        input.pool_words, input.down_bytes, input.pool_bytes);
    if (auto err = cudaGetLastError())
        return err;
    if (save) {
        save_routes<<<dim3(H / 512, routes), 128, 0, stream>>>(input.ids, partial, input.rot,
                                                               static_cast<float *>(output));
    } else {
        merge<<<dim3(H / 512, rows), 128, 0, stream>>>(input.ids, input.weights, partial, input.rot,
                                                       input.resident_ids, input.saved,
                                                       static_cast<__nv_bfloat16 *>(output));
    }
    return cudaGetLastError();
}
} // namespace trellis
