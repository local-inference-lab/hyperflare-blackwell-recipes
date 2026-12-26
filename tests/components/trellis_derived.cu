// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
#ifdef BUILD_REFERENCE
#define trellis reference
#include "experts.cu"
#include <cstring>
extern "C" cudaError_t native(const void *args, void *scratch, void *out) {
    reference::Inputs x;
    std::memcpy(&x, args, sizeof(x));
    return reference::launch(x, 1, scratch, out, true, nullptr);
}
#else
#include "derived_launch.cuh"
#include "launch.cuh"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

extern "C" cudaError_t native(const void *, void *, void *);
namespace {
using namespace trellis;
constexpr int width = FLARE_TRELLIS_INTERMEDIATE;
constexpr int selected[] = {0, 7, 83, 209, 310, 383};
constexpr int rates[] = {0, 1, 2, 3, 0, 3};
constexpr int tile[] = {16, 20, 24, 32};
using U = Layout<width, 160, 768>;
using D = Layout<5120, width / 32, 384>;

void check(cudaError_t e) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}
void require(bool ok, const char *message) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(1);
    }
}
template <class T> T *buffer(size_t n) {
    T *p;
    check(cudaMalloc(&p, n * sizeof(T)));
    check(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}
template <class T> T *send(const std::vector<T> &v) {
    auto *p = buffer<T>(v.size());
    check(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
template <class T> std::vector<T> get(const T *p, size_t n) {
    std::vector<T> v(n);
    check(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

uint32_t next(uint32_t &x) {
    x ^= x << 13;
    x ^= x >> 17;
    return x ^= x << 5;
}
struct Fixture {
    std::vector<int64_t> up, down;
    std::vector<int> rate;
    int64_t words;
    uint32_t *pool;
    Fixture() : up(768, -1), down(384, -1), rate(384, -1) {
        std::vector<uint32_t> p;
        uint32_t state = 71;
        for (int i = 0; i < 6; ++i) {
            int e = selected[i];
            rate[e] = rates[i];
            for (int part = 0; part < 3; ++part) {
                (part == 2 ? down[e] : up[2 * e + part]) = p.size();
                for (int j = 0; j < 5120 * width / 256 * tile[rates[i]]; ++j)
                    p.push_back(next(state));
            }
        }
        words = p.size();
        pool = send(p);
    }
};

template <class T> struct Matrix {
    static constexpr bool down = T::sections == 384;
    static constexpr int sections = down ? 1 : 2;
    static constexpr int groups = T::groups * T::sections;
    static constexpr int n = 6 * sections * T::groups;
    std::vector<uint8_t> source;
    uint8_t *original;
    ScaleView view;
    int corrections;
    Matrix(const Fixture &f) : source(T::pos + 3 * n) {
        // Native one-bit planes plus exactly one absolute exception per active group.
        const int64_t values = T::pos + 2 * n;
        std::memcpy(source.data(), &values, 8);
        uint32_t state = 1327;
        for (int i = 0; i < 6 * sections; ++i) {
            const int s = selected[i / sections] * sections + i % sections;
            for (int r = 0; r < T::rows; ++r)
                source[1024 + s * T::rows + r] = 119 + (r + s) % 4;
            for (int g = 0; g < T::groups; ++g) {
                int k = i * T::groups + g, page = g / 32;
                for (int j = 0; j < 64; ++j)
                    source[T::code + 64 * (s * T::groups + g) + j] = next(state);
                if (g % 32 == 0)
                    reinterpret_cast<uint32_t *>(source.data() + T::page)[s * T::pages + page] = k;
                reinterpret_cast<uint16_t *>(source.data() + T::off)[s * T::pre + g + page + 1] = g % 32 + 1;
                reinterpret_cast<uint16_t *>(source.data() + T::pos)[k] = (37 * g + 3 * s) % 512;
                source[values + k] = 115 + k % 3;
            }
        }
        original = send(source);
        auto *samples = buffer<uint16_t>(T::size * T::cols);
        for (int i = 0; i < 6 * sections; ++i) {
            int e = selected[i / sections], s = e * sections + i % sections;
            int64_t offset = down ? f.down[e] : f.up[s ^ 1];
            int *index = send(std::vector<int>{s});
            check(read_bank(down, f.rate[e], f.pool + offset, index, 1, original, source.size(), samples,
                            nullptr));
            check(cudaFree(index));
        }
        auto *pairs = buffer<uint16_t>(T::size);
        auto *ex = buffer<uint16_t>(T::size * T::cols);
        auto *ends = buffer<int>(groups), *used = buffer<int>(256);
        check(count_residuals(down, samples, pairs, ex, ends, used, nullptr));
        auto counts = get(ends, groups), dict = get(used, 256);
        std::partial_sum(counts.begin(), counts.end(), counts.begin());
        corrections = counts.back();
        require(corrections > n, "no fitted residuals");
        check(cudaMemcpy(ends, counts.data(), groups * sizeof(int), cudaMemcpyHostToDevice));
        std::vector<uint8_t> header(1024);
        int64_t count = corrections;
        std::memcpy(header.data(), &count, 8);
        int entries = 0;
        for (int j = 0; j < 256; ++j) {
            if (dict[j]) {
                require(entries < 128, "dictionary overflow");
                header[16 + entries] = j;
                dict[j] = entries++;
            } else
                dict[j] = -1;
        }
        auto *codes = send(dict);
        auto *errors = buffer<int>(1);
        int64_t bytes = align16(T::entries + 2 * count);
        auto *data = buffer<uint8_t>(bytes);
        check(cudaMemcpy(data, header.data(), 1024, cudaMemcpyHostToDevice));
        check(cudaMemcpy(data + 1024, pairs, T::size * 2, cudaMemcpyDeviceToDevice));
        check(store_residuals(down, samples, ex, ends, codes, data, bytes, errors, nullptr));
        require(!get(errors, 1)[0], "residual verifier");
        for (void *p : std::vector<void *>{samples, pairs, ex, ends, used, codes, errors})
            check(cudaFree(p));
        const int64_t extent = align16(T::pos + 3 * count);
        view = {data, bytes, buffer<uint8_t>(extent + 128), extent};
    }

    void poison() { check(cudaMemset(view.out, 0xa5, view.bytes + 128)); }
    void verify(const std::vector<int> &active) const {
        auto dst = get(view.out, view.bytes + 128);
        const int64_t values = T::pos + 2ll * corrections;
        require(*reinterpret_cast<const int64_t *>(dst.data()) == values, "CSF value offset");
        for (int i = 0; i < 128; ++i)
            require(dst[view.bytes + i] == 0xa5, "write past workspace");
        // Independently unpack the native byte plane and absolute overrides on the host.
        for (int s = 0; s < T::sections; ++s) {
            if (!active[s / sections]) {
                for (int r = 0; r < T::rows; ++r)
                    require(dst[1024 + s * T::rows + r] == 0xa5, "inactive row");
                for (int j = 0; j < T::groups * 64; ++j)
                    require(dst[T::code + 64 * s * T::groups + j] == 0xa5, "inactive plane");
                continue;
            }
            for (int g = 0; g < T::groups; ++g) {
                auto decode = [&](const uint8_t *p, int n, uint8_t *out) {
                    int page = g / 32;
                    int base = reinterpret_cast<const uint32_t *>(p + T::page)[s * T::pages + page];
                    auto *off = reinterpret_cast<const uint16_t *>(p + T::off) + s * T::pre + g + page;
                    require(base >= 0 && base <= n && off[0] <= off[1] && off[1] <= n - base, "page bound");
                    for (int j = 0; j < 512; ++j) {
                        int bit = p[T::code + 64 * (s * T::groups + g) + j / 8] >> (j % 8) & 1;
                        out[j] = p[1024 + s * T::rows + 128 * (g / T::cg) + j / 4] + bit;
                    }
                    int last = -1;
                    for (int k = base + off[0]; k < base + off[1]; ++k) {
                        int pos = reinterpret_cast<const uint16_t *>(p + T::pos)[k];
                        require(pos > last && pos < 512, "exception order");
                        out[pos] = p[T::pos + 2 * n + k];
                        last = pos;
                    }
                };
                uint8_t ref[512], got[512];
                decode(source.data(), n, ref);
                decode(dst.data(), corrections, got);
                require(!std::memcmp(ref, got, 512), "prompt scale bytes");
            }
        }
    }
};
} // namespace

int main() {
    using namespace trellis;
    check(cudaSetDevice(0));
    Fixture f;
    Matrix<U> up(f);
    Matrix<D> down(f);
    auto *active = buffer<int>(384), *r = send(f.rate);
    auto *a = send(f.up), *b = send(f.down), *limit = send(std::vector<int64_t>{f.words * 4});
    for (const auto &wave : std::vector<std::vector<int>>{{383, 0, 7, -1, 0}, {310, 83, 7, 209}, {-1, -1}}) {
        up.poison();
        down.poison();
        auto *ids = send(wave);
        check(expand_scales(ids, wave.size(), active, r, a, b, f.pool, f.words, limit, up.view, down.view,
                            nullptr));
        std::vector<int> want(384);
        for (int e : wave)
            if (e >= 0)
                want[e] = 1;
        require(get(active, 384) == want, "route mask");
        up.verify(want);
        down.verify(want);
        check(cudaFree(ids));
    }
    uint32_t state = 8787;
    std::vector<uint16_t> x(5120);
    for (auto &v : x)
        v = (next(state) & 0x807f) | 0x3e00;
    auto *ids = send(std::vector<int>(selected, selected + 6));
    auto *rot = send(std::vector<uint16_t>(2 * 5120 + 385 * 3 * width, 0x3c00));
    Inputs in{send(x),
              ids,
              send(std::vector<float>(6, 0.125f)),
              f.pool,
              a,
              b,
              r,
              up.original,
              down.original,
              rot,
              nullptr,
              nullptr,
              nullptr,
              limit,
              f.words,
              int64_t(up.source.size()),
              int64_t(down.source.size()),
              nullptr,
              nullptr,
              0};
    constexpr int length = 6 * 5120;
    auto *tmp = buffer<uint8_t>(scratch_bytes(1));
    auto *saved = buffer<float>(length);
    check(native(&in, tmp, saved));
    auto ref = get(saved, length);
    in.up_scales = up.view.data;
    in.down_scales = down.view.data;
    in.up_bytes = up.view.size;
    in.down_bytes = down.view.size;
    check(cudaMemset(saved, 0xff, length * sizeof(float)));
    check(cudaMemset(tmp, 0xff, scratch_bytes(1)));
    check(launch(in, 1, tmp, saved, true, nullptr));
    auto got = get(saved, length);
    for (int i = 0; i < 6; ++i) {
        int nonzero = 0;
        for (int j = i * 5120; j < (i + 1) * 5120; ++j) {
            require(std::isfinite(ref[j]), "reference is nonfinite");
            nonzero += ref[j] != 0.f;
        }
        require(nonzero > 0, "empty reference route");
    }
    require(!std::memcmp(ref.data(), got.data(), length * sizeof(float)), "fused route bits");
    std::printf("PASS width=%d routes=6 floats=%d waves=3 residuals=%d/%d\n", width, length, up.corrections,
                down.corrections);
}
#endif
