// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#include "resident.cuh"

#include <array>
#include <cassert>
#include <cstdint>

int main() {
    using namespace tiered_moe::resident;
    constexpr int experts = 384;
    int32_t rates[2 * experts] = {};
    rates[experts + 383] = 1;
    const int64_t sizes[] = {12288, 24576};
    const int64_t offsets[] = {36864, 49152, 86016, 122880};
    for (int cases = 0; cases < 256; ++cases) {
        std::array<int64_t, experts * 2> w13;
        std::array<int64_t, experts> w2;
        w13.fill(-1);
        w2.fill(-1);
        uint8_t unpack[4] = {};
        uint8_t ready[experts] = {};
        const int ids[] = {383, 0, 256, 2};
        for (int u = 0; u < 4; ++u) {
            const int slot = 3 - u;
            const int state = (cases >> (2 * u)) & 3;
            unpack[slot] = state == 2;
            bind_ready(1, experts, ids[u], state == 3 ? -1 : slot, state == 1 ? 0 : -1,
                       unpack, offsets, rates, sizes, w13.data(), w2.data(), ready);
        }
        for (int e = -1; e <= experts; ++e) {
            int slot = -1;
            for (int u = 0; u < 4; ++u) {
                if (e == ids[u] && ((cases >> (2 * u)) & 3) == 0) slot = 3 - u;
            }
            const bool valid = e >= 0 && e < experts;
            if (valid) {
                if (slot < 0) {
                    assert(w13[2 * e] == -1 && w13[2 * e + 1] == -1 && w2[e] == -1);
                } else {
                    const int bytes = e == 383 ? 8192 : 4096;
                    assert(w13[2 * e] * 4 == offsets[slot]);
                    assert(w13[2 * e + 1] * 4 == offsets[slot] + bytes);
                    assert(w2[e] * 4 == offsets[slot] + 2 * bytes);
                }
            }
            for (const float w : {0.0f, 0.125f, 0.75f}) {
                int32_t a, b;
                float x, y;
                split_route(experts, ready, e, w, a, x, b, y);
                assert(a == (slot >= 0 ? e : -1) && x == (slot >= 0 ? w : 0.0f));
                assert(b == (valid && slot < 0 ? e : -1) && y == (valid && slot < 0 ? w : 0.0f));
            }
        }
    }
}
