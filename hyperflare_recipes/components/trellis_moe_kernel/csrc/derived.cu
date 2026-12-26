// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
#include "derived.cuh"
#include "derived_launch.cuh"

namespace trellis {
namespace {
using Up = Layout<FLARE_TRELLIS_INTERMEDIATE, 160, 768>;
using Down = Layout<5120, FLARE_TRELLIS_INTERMEDIATE / 32, 384>;
static_assert(Up::groups == Down::groups && i64(Up::rows) * Up::cols == i64(Down::rows) * Down::cols);

template <class T, int R> FI float block_sum(const u32 *weights, int c, int col, int lane) {
    const Lc lc = lane_const<R>(lane);
    u32 b[2][2][2];
    cfor<2>([&]<int h>() {
        const auto *p = weights + ((2 * col + ((lane & 3) >> 1)) * (T::rows / 16) + 2 * c + h) * TWR<R>;
        Raw<R> raw;
        raw.w[0] = p[lc.oa];
        raw.w[1] = p[lc.ob];
        if constexpr (R > 0)
            raw.w[2] = p[lc.ob + 1];
        decode16s<R>(raw, lc, b[h]);
    });
    return magnitude<R>(b, lane);
}

template <class T> FI int cell(int section, int row, int col) {
    return (section * T::rows + row) * T::cols + col;
}

// Read each rate bank in bounded batches. Slots are not expert IDs and
// the gate and up matrices appear in the opposite order in CSF.
template <class T, int R>
__global__ void observe(const u32 *bank, const int *sections, const u8 *source, i64 bytes, u16 *samples) {
    const int g = blockIdx.x, lane = threadIdx.x & 31, c = 4 * (g / T::cg) + threadIdx.x / 32;
    const int section = sections[blockIdx.y], col = 4 * (g % T::cg);
    if (unsigned(section) >= T::sections)
        __trap();
    const auto *weights = bank + blockIdx.y * (T::rows * T::cols / 8) * TWR<R>;
    const auto table = csf<T::rows, T::cols, T::sections>(source, bytes);
#if FLARE_TRELLIS_INTERMEDIATE == 2304
    alignas(16) __shared__ u32 sh[4][32][4];
#else
    __shared__ u32 sh[4][32][4];
#endif
    u32 word;
    scale_words<T::rows, T::cols, 1>(table, section, c, col / 4, sh[threadIdx.x / 32], lane, &word);
    const int r = 32 * c + 8 * (lane & 3) + (lane >> 2);
    cfor<4>([&]<int j>() {
        const int twice = min(255, int(2 * block_sum<T, R>(weights, c, col + j, lane)));
        samples[cell<T>(section, r, col + j)] = ((word >> (8 * j)) & 255) | (twice << 8);
    });
}

// Moving the threshold past a sample adds one error for an exact base
// and removes one for base+1. Other values already require an exception.
template <class T> __global__ void fit(const u16 *samples, u16 *pairs, u16 *exceptions, int *used) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= T::size)
        return;
    const auto *x = samples + row * T::cols;
    int histogram[256] = {};
    for (int i = 0; i < T::cols; ++i)
        ++histogram[x[i] & 255];
    int median = 0, n = 0;
    while (n + histogram[median] <= T::cols / 2)
        n += histogram[median++];
    int errors = T::cols + 1, base = 0, threshold = 0;
    for (int b = max(0, median - 1); b <= min(254, median + 1); ++b) {
        int change[256] = {};
        for (int i = 0; i < T::cols; ++i) {
            const int v = x[i] & 255;
            change[x[i] >> 8] += (v == b) - (v == b + 1);
        }
        int e = T::cols - histogram[b];
        for (int t = 0; t < 256; ++t) {
            if (e < errors) {
                errors = e;
                base = b;
                threshold = t;
            }
            e += change[t];
        }
    }
    pairs[row] = base | (threshold << 8);
    for (int i = 0; i < T::cols; ++i) {
        const int value = ((x[i] & 255) - ((x[i] >> 8) < threshold)) & 255;
        exceptions[row * T::cols + i] = value == base ? 256 : value;
        if (value != base)
            atomicExch(used + value, 1);
    }
}

// One warp per group. Count first, then use the inclusive scan of counts
// to emit positions in increasing order without atomics or fixed page caps.
template <class T, bool Write>
__global__ void encode(const u16 *exceptions, int *ends, const int *codes, u8 *dst, i64 bytes) {
    const int lane = threadIdx.x & 31, i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (i >= T::sections * T::groups)
        return;
    const int section = i / T::groups, g = i % T::groups, page = g / 32;
    int start = 0;
    if constexpr (Write) {
        start = i ? ends[i - 1] : 0;
        const int p = i - g % 32, base = p ? ends[p - 1] : 0;
        auto *off = reinterpret_cast<u16 *>(dst + T::doff) + section * T::pre + g + page;
        if (base < 0 || start < base || ends[i] < start || ends[i] - base > 16384 ||
            ends[i] > T::size * T::cols || T::entries + 2ll * ends[i] > bytes)
            __trap();
        if (lane == 0) {
            if (g % 32 == 0) {
                reinterpret_cast<u32 *>(dst + T::dpage)[section * T::pages + page] = base;
                off[0] = 0;
            }
            off[1] = ends[i] - base;
        }
    }
    int count = 0;
    for (int pos = lane; pos < 512; pos += 32) {
        const int v = exceptions[cell<T>(section, 128 * (g / T::cg) + pos / 4, 4 * (g % T::cg) + pos % 4)];
        const u32 mask = __ballot_sync(0xffffffff, v != 256);
        if constexpr (Write) {
            if (v != 256) {
                const int k = start + count + __popc(mask & ((1u << lane) - 1));
                if (k >= ends[i] || unsigned(v) >= 256 || unsigned(codes[v]) >= 128)
                    __trap();
                reinterpret_cast<u16 *>(dst + T::entries)[k] = pos | (codes[v] << 9);
            }
        }
        count += __popc(mask);
    }
    if constexpr (!Write) {
        if (lane == 0)
            ends[i] = count;
    }
}

template <class T> __global__ void verify(const u16 *samples, const u8 *data, i64 bytes, int *errors) {
    const int section = blockIdx.y, g = blockIdx.x;
    const int c = 4 * (g / T::cg) + threadIdx.x / 32, lane = threadIdx.x & 31;
    const int row = 32 * c + 8 * (lane & 3) + (lane >> 2);
#if FLARE_TRELLIS_INTERMEDIATE == 2304
    alignas(16) __shared__ u32 sh[4][32][4];
#else
    __shared__ u32 sh[4][32][4];
#endif
    const Derived<T> table(data, bytes);
    u32 word;
    const float threshold =
        residual_words<1>(table, section, c, g % T::cg, sh[threadIdx.x / 32], lane, &word);
    cfor<4>([&]<int j>() {
        const auto x = samples[cell<T>(section, row, 4 * (g % T::cg) + j)];
        const u8 got = (word >> (8 * j)) + ((x >> 8) < 2 * threshold);
        if (got != (x & 255))
            atomicAdd(errors, 1);
    });
}

// Keep packed e2m1 nibbles for rates 0..2 so one m16n8k64 mxf4 MMA computes
// the exact 32-weight magnitude sum for all 32 rows of a warp.
template <int R> FI void decode16p(const Raw<R> &v, const Lc &c, u32 (&p)[2]) {
    u32 s[16];
    if constexpr (R == 0) {
        const u32 w[2] = {fun(v.w[0], v.w[1], 16), v.w[1]};
        cfor<2>([&]<int j>() {
            cfor<4>([&]<int m>() {
                const u32 y = w[j] >> (2 * m);
                s[8 * j + 7 - m] = zlo(y);
                s[8 * j + 3 - m] = zmid(y);
            });
        });
    }
    if constexpr (R == 1) {
        const u32 w1 = fun(v.w[1], v.w[2], c.s0),
                  w0 = fun(c.early ? v.w[0] : v.w[1], c.early ? v.w[1] : v.w[2], c.s1);
        cfor<8>([&]<int q>() {
            const u32 st = zlo((q < 4 ? w0 : w1) >> (5 * (3 - (q & 3))));
            s[2 * q] = st;
            s[2 * q + 1] = zlo(st * 1664525u + 1013904223u);
        });
    }
    if constexpr (R == 2) {
        const u32 w2 = fun(v.w[1], v.w[2], c.s0), w1 = (u32)((((u64)v.w[1] << 32) | v.w[2]) >> c.s1),
                  w0 = fun(v.w[0], v.w[1], c.s0 + 1);
        cfor<16>([&]<int t>() {
            constexpr int k = 15 - t;
            s[t] = zlo(k < 6 ? w2 >> (3 * k) : k < 11 ? w1 >> (3 * (k - 6)) : w0 >> (3 * (k - 11)));
        });
    }
    u32 x[16];
    cfor<16>([&]<int t>() { x[t] = law(s[t]); });
    cfor<2>([&]<int h>() {
        const u32 *y = x + 8 * h;
        p[h] = e2m1s(sum2c<SC2>(y[0], y[4]), sum2c<SC2>(y[1], y[5]), sum2c<SC2>(y[2], y[6]),
                     sum2c<SC2>(y[3], y[7]));
    });
}

FI void asum64(float *c, u32 a0, u32 a1, u32 a2, u32 a3, u32 bv, u32 bw, u32 one) {
    asm("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10}, %11, {0,0}, %11, {0,0};"
        : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bv), "r"(bw), "f"(0.0f), "r"(one));
}

FI void asum32(float *c, u32 a0, u32 a1, u32 a2, u32 a3, u32 bv, u32 one) {
    asm("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%8}, {%0,%1,%2,%3}, %9, {0,0}, %9, {0,0};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bv), "r"(one));
}

template <bool L1NoAlloc> FI u32 ld_weight(const u32 *p, u64 pol) {
    u32 r;
    if constexpr (L1NoAlloc)
        asm("ld.global.nc.L1::no_allocate.L2::cache_hint.b32 %0, [%1], %2;"
            : "=r"(r)
            : "l"(p), "l"(pol));
    else
        asm("ld.global.nc.L2::cache_hint.b32 %0, [%1], %2;" : "=r"(r) : "l"(p), "l"(pol));
    return r;
}

FI uint2 ld_weight_v2_l1no(const u32 *p, u64 pol) {
    u32 r0, r1;
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.b32 {%0, %1}, [%2], %3;"
        : "=r"(r0), "=r"(r1)
        : "l"(p), "l"(pol));
    return make_uint2(r0, r1);
}

// Rates 0 and 3 cover each 16x16 tile cleanly with one coalesced load per lane
// plus one warp shuffle, cutting global load issue by 2x-3x without L1 thrash.
template <int R> FI void load_tile(const u32 *a, const Lc &lc, u32 lane, u64 pol, Raw<R> &v) {
    if constexpr (R == 0) {
        const u32 w1 = ld_weight<true>(a + lc.ob, pol);
        const u32 src = (lane & 1u) ? (lane - 1u) : ((lane - 3u) & 31u);
        v.w[0] = __shfl_sync(0xffffffffu, w1, src);
        v.w[1] = w1;
    } else if constexpr (R == 3) {
        const uint2 pr = ld_weight_v2_l1no(a + lc.ob, pol);
        const u32 src = (lane & 1u) ? (lane - 1u) : ((lane - 3u) & 31u);
        v.w[0] = __shfl_sync(0xffffffffu, pr.y, src);
        v.w[1] = pr.x;
        v.w[2] = pr.y;
    } else {
        v.w[0] = ld_weight<false>(a + lc.oa, pol);
        v.w[1] = ld_weight<false>(a + lc.ob, pol);
        v.w[2] = ld_weight<false>(a + lc.ob + 1, pol);
    }
}

struct ScaleTable {
    const u8 *src;
    u8 *dst;
    i64 bytes;
    i64 code, page, off, pos, dpage, doff, entries;
    int rows, cg, groups, pages, pre;
    u32 count;

    FI u32 boundary(int section, int g) const {
        const u32 base = reinterpret_cast<const u32 *>(src + dpage)[i64(section) * pages + (g >> 5)];
        const u32 of = reinterpret_cast<const u16 *>(src + doff)[i64(section) * pre + g + (g >> 5)];
        if (base > count || of > count - base)
            __trap();
        return base + of;
    }
    FI u32 row(int section, int r) const {
        return reinterpret_cast<const u16 *>(src + 1024)[i64(section) * rows + r];
    }
    FI u32 entry(u32 i) const { return reinterpret_cast<const u16 *>(src + entries)[i]; }
    FI u32 residual(u32 e) const { return src[16 + (e >> 9)]; }
};

template <class T> FI ScaleTable make_table(const Derived<T> &tbl, u8 *dst, i64 bytes) {
    return ScaleTable{tbl.data, dst, bytes, T::code, T::page, T::off, T::pos, T::dpage, T::doff,
                      T::entries, T::rows, T::cg, T::groups, T::pages, T::pre, tbl.count};
}

__global__ void mark(const int *ids, int n, int *active) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < unsigned(n) && unsigned(ids[i]) < 384)
        atomicExch(active + ids[i], 1);
}

// One warp expands one 128x4 scale group with zero CTA barriers.
template <int R>
FI void expand_group_warp(const u32 *__restrict__ weights, int section, int g, const ScaleTable &L,
                          u8 *__restrict__ bits, u8 *__restrict__ base, u32 lane, u64 pol) {
    const int NT = L.rows >> 4;
    constexpr int TW = TWR<R>;
    const int ST = 2 * NT * TW;
    const Lc lc = lane_const<R>(lane);
    const u32 one = 0x7f7f7f7fu;
    u32 b1, b2;
    if constexpr (R == 3) {
        b1 = lane < 16u ? 0x38383838u : 0u;
        b2 = lane < 16u ? 0u : 0x38383838u;
    } else {
        const u32 nb = (lane & 8u) ? 0x20202020u : 0x02020202u;
        b1 = lane < 16u ? nb : 0u;
        b2 = lane < 16u ? 0u : nb;
    }
    const int rg = g / L.cg, k0 = g - rg * L.cg;
    const int r = 8 * (lane & 3) + (lane >> 2);
    const u32 *a_base = weights + ((8 * k0 + ((lane & 3) >> 1)) * NT + 8 * rg) * TW;

    for (int i3 = 0; i3 < 4; ++i3) {
        const int n = 32 * i3 + r;
        const u32 pair = L.row(section, 128 * rg + n);
        const float th = float(pair >> 8) * 0.5f;
        const u32 *a = a_base + 2 * i3 * TW;
        u32 code = 0;
        // Two-wide batch keeps 4 tiles in flight per half with zero register spills.
        cfor<2>([&]<int h>() {
            Raw<R> v[2][2];
            cfor<2>([&]<int jj>() {
                cfor<2>([&]<int m>() {
                    load_tile<R>(a + (2 * h + jj) * ST + m * TW, lc, lane, pol, v[jj][m]);
                });
            });
            cfor<2>([&]<int jj>() {
                float f[4];
                float y;
                if constexpr (R < 3) {
                    u32 e0[2], e1[2];
                    decode16p<R>(v[jj][0], lc, e0);
                    decode16p<R>(v[jj][1], lc, e1);
                    constexpr u32 M = 0x77777777u;
                    asum64(f, e0[0] & M, e0[1] & M, e1[0] & M, e1[1] & M, b1, b2, one);
                    y = f[0] + f[2];
                } else {
                    f[0] = f[1] = f[2] = f[3] = 0.0f;
                    u32 e[2][2];
                    constexpr u32 M = 0x7f7f7f7fu;
                    decode16s<3>(v[jj][0], lc, e);
                    asum32(f, e[0][0] & M, e[1][0] & M, e[0][1] & M, e[1][1] & M, b1, one);
                    decode16s<3>(v[jj][1], lc, e);
                    asum32(f, e[0][0] & M, e[1][0] & M, e[0][1] & M, e[1][1] & M, b2, one);
                    y = (lane & 1u) ? f[2] : f[0];
                }
                if (y < th)
                    code |= 1u << (2 * h + jj);
            });
        });
        bits[n] = u8(code);
        if (k0 == 0)
            base[n] = u8(pair);
    }
    __syncwarp();

    // Keep all exceptions, including bit flips. Native absolute values
    // override the predicted bit plane; page boundaries stay identical.
    const u32 p4 = reinterpret_cast<const u32 *>(bits)[lane];
    const u32 t = (p4 & 0x000f000fu) | ((p4 >> 4) & 0x00f000f0u);
    reinterpret_cast<u16 *>(L.dst + L.code + 64ll * (i64(section) * L.groups + g))[lane] = u16(t | (t >> 8));
    if (k0 == 0)
        reinterpret_cast<u32 *>(L.dst + 1024 + i64(section) * L.rows + 128 * rg)[lane] =
            reinterpret_cast<const u32 *>(base)[lane];

    const int page = g >> 5;
    const u32 lo = L.boundary(section, g), hi = L.boundary(section, g + 1);
    const i64 values = L.pos + 2ll * L.count;
    if (hi < lo || values + (values - L.pos) / 2 > L.bytes)
        __trap();
    if (lane == 0u) {
        auto *offset = reinterpret_cast<u16 *>(L.dst + L.off) + i64(section) * L.pre + g + page;
        const u32 pbase = L.boundary(section, g & ~31);
        if (pbase > lo || hi - pbase > 16384u)
            __trap();
        if ((g & 31) == 0) {
            reinterpret_cast<u32 *>(L.dst + L.page)[i64(section) * L.pages + page] = pbase;
            offset[0] = 0;
        }
        offset[1] = u16(hi - pbase);
    }
    for (u32 j = lo + lane; j < hi; j += 32u) {
        const u32 e = L.entry(j), pos = e & 511u, bit = (bits[pos >> 2] >> (pos & 3)) & 1u;
        reinterpret_cast<u16 *>(L.dst + L.pos)[j] = u16(pos);
        L.dst[values + j] = u8(L.residual(e) + bit);
    }
    __syncwarp();
}

__global__ __launch_bounds__(256, 4) void expand_fused(
    const int *__restrict__ active, const int *__restrict__ rates, const i64 *__restrict__ base13,
    const i64 *__restrict__ base2, const u32 *__restrict__ pool, i64 words, const i64 *__restrict__ mapped,
    const u8 *__restrict__ up_src, i64 up_size, u8 *__restrict__ up_out, i64 up_bytes,
    const u8 *__restrict__ dn_src, i64 dn_size, u8 *__restrict__ dn_out, i64 dn_bytes) {
    constexpr int WP = 8;
    const Derived<Up> up_tbl(up_src, up_size);
    const Derived<Down> dn_tbl(dn_src, dn_size);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *reinterpret_cast<i64 *>(up_out) = Up::pos + 2ll * up_tbl.count;
        *reinterpret_cast<i64 *>(dn_out) = Down::pos + 2ll * dn_tbl.count;
    }

    struct alignas(16) Sh {
        u8 bits[WP][128];
        u8 base[WP][128];
        u16 active_ids[384];
        ScaleTable tables[2];
        int na;
    };
    __shared__ Sh sh;

    const u32 lane = threadIdx.x & 31u;
    const int wi = threadIdx.x >> 5;
    if (wi == 0) {
        if (lane == 0u) {
            sh.tables[0] = make_table(up_tbl, up_out, up_bytes);
            sh.tables[1] = make_table(dn_tbl, dn_out, dn_bytes);
        }
        int count = 0;
        for (int b = 0; b < 384; b += 32) {
            const bool act = active[b + lane] != 0;
            const u32 m = __ballot_sync(0xffffffffu, act);
            if (act)
                sh.active_ids[count + __popc(m & ((1u << lane) - 1u))] = u16(b + lane);
            count += __popc(m);
        }
        if (lane == 0u)
            sh.na = count;
    }
    __syncthreads();
    const int na = sh.na;
    if (na == 0)
        return;

    const i64 limit = mapped ? *mapped / 4 : words;
    if (limit <= 0)
        __trap();
    const u64 pol = evict_first();

    constexpr int G = Up::groups;
    constexpr int groups_per_exp = 3 * G;
    const int total = na * groups_per_exp;
    const int warp_global = blockIdx.x * WP + wi;
    const int warp_stride = gridDim.x * WP;
    u8 *const bits = sh.bits[wi];
    u8 *const base = sh.base[wi];

    for (int task = warp_global; task < total; task += warp_stride) {
        const int a = task / groups_per_exp;
        const int rem = task - a * groups_per_exp;
        const int sec_kind = rem / G;
        const int g = rem - sec_kind * G;
        const int e = int(sh.active_ids[a]);
        const int rate = rates[e];
        const int tw = rate == 0 ? 16 : rate == 1 ? 20 : rate == 2 ? 24 : 32;
        if (unsigned(rate) > 3u)
            __trap();
        const bool is_up = sec_kind < 2;
        const int section = is_up ? (2 * e + sec_kind) : e;
        const i64 offset = is_up ? base13[section ^ 1] : base2[section];
        const i64 need = i64(Up::rows) * Up::cols / 8 * tw;
        if (offset < 0 || (offset & 3) || offset > limit - need)
            __trap();
        const u32 *w = pool + offset;
        const ScaleTable &L = sh.tables[is_up ? 0 : 1];
        cfor<4>([&]<int r>() {
            if (rate == r)
                expand_group_warp<r>(w, section, g, L, bits, base, lane, pol);
        });
    }
}
} // namespace

cudaError_t read_bank(bool down, int rate, const u32 *bank, const int *sections, int n, const u8 *src,
                      i64 bytes, u16 *samples, cudaStream_t stream) {
    auto launch = [&]<class T>() {
        const dim3 grid(T::groups, n);
        auto call = [&]<int r>() {
            observe<T, r><<<grid, 128, 0, stream>>>(bank, sections, src, bytes, samples);
        };
        switch (rate) {
        case 0:
            call.template operator()<0>();
            break;
        case 1:
            call.template operator()<1>();
            break;
        case 2:
            call.template operator()<2>();
            break;
        case 3:
            call.template operator()<3>();
            break;
        }
    };
    if (down)
        launch.template operator()<Down>();
    else
        launch.template operator()<Up>();
    return cudaGetLastError();
}

cudaError_t count_residuals(bool down, const u16 *samples, u16 *pairs, u16 *exceptions, int *ends, int *used,
                            cudaStream_t stream) {
    auto launch = [&]<class T>() {
        fit<T><<<T::size / 128, 128, 0, stream>>>(samples, pairs, exceptions, used);
        encode<T, false>
            <<<(T::groups * T::sections + 3) / 4, 128, 0, stream>>>(exceptions, ends, nullptr, nullptr, 0);
    };
    if (down)
        launch.template operator()<Down>();
    else
        launch.template operator()<Up>();
    return cudaGetLastError();
}

cudaError_t store_residuals(bool down, const u16 *samples, const u16 *exceptions, int *ends, const int *codes,
                            u8 *out, i64 bytes, int *errors, cudaStream_t stream) {
    auto launch = [&]<class T>() {
        encode<T, true>
            <<<(T::groups * T::sections + 3) / 4, 128, 0, stream>>>(exceptions, ends, codes, out, bytes);
        verify<T><<<dim3(T::groups, T::sections), 128, 0, stream>>>(samples, out, bytes, errors);
    };
    if (down)
        launch.template operator()<Down>();
    else
        launch.template operator()<Up>();
    return cudaGetLastError();
}

cudaError_t expand_scales(const int *ids, int n, int *active, const int *rates, const i64 *base13,
                          const i64 *base2, const u32 *pool, i64 words, const i64 *mapped, ScaleView up,
                          ScaleView down, cudaStream_t stream) {
    int dev = 0, sms = 0;
    cudaError_t status = cudaGetDevice(&dev);
    if (status != cudaSuccess)
        return status;
    status = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    if (status != cudaSuccess)
        return status;
    status = cudaMemsetAsync(active, 0, 384 * sizeof(int), stream);
    if (status != cudaSuccess || n <= 0)
        return status;
    mark<<<(unsigned(n) + 127) / 128, 128, 0, stream>>>(ids, n, active);
    expand_fused<<<4 * sms, 256, 0, stream>>>(active, rates, base13, base2, pool, words, mapped, up.data,
                                              up.size, up.out, up.bytes, down.data, down.size, down.out,
                                              down.bytes);
    return cudaGetLastError();
}
} // namespace trellis
