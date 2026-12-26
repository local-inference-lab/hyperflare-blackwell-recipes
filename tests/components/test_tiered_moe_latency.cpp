// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
#include <cassert>
#include <cmath>
#include <cstdint>
#include "refill.cuh"

using namespace tiered_moe;

int main() {
#ifdef FLARE_MOE_FIRST_DEMAND
    constexpr bool first = true;
#else
    constexpr bool first = false;
#endif
    constexpr float offset = first ? 8.f : 1.f;
    int32_t data[VramEviction::Planes]{};
    VramEviction history{data, 1, 0, 1, 40, 81};
    for (int i = 0; i < 4; ++i) {
        assert(history.may_admit(0, true) == (first || i >= 2));
        history.touch(0, true);
        assert(history.admit(0, true) == (first || i >= 2));
        assert(!history.admit(0, false));
    }
    const auto expected = 2u + uint32_t(VramEviction::bits(4.02f / (offset + 1.f)));
    assert(history.score(0, 41) == expected);
    assert(history.score(-1, 41) == 0);
    assert(history.score(0, 1) == 1);
    RefillCandidate refill{41, 0, 4.f};
    assert(refill.worth(history) == expected);
    assert(std::abs(refill.score(history) - (4.f * std::exp2(-1.f / 1024.f) + 0.02f) / (offset + 1.f)) < 1e-6);
}
