// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cassert>
#include <cstdio>
#include "prefetch_policy.cuh"
#include "refill.cuh"

using namespace tiered_moe;

static void check_slabs(int classes, int rows) {
    auto limits = prefetch_limits(2, true, false, 8);
    assert(limits.budget == 1 && limits.probability_floor == 0.85f);
    assert(limits.miss_probability(1.0f, 0.0f) == 1.0f);
    assert(limits.miss_probability(0.12f, 0.1f) == 1.0f - 0.12f);
    int32_t state[VramEviction::Planes * 8] = {};
    VramEviction h{state, classes, 0, classes, 40, 0};
    for (int r = 0; r < classes; ++r) {
        float miss = 1.0f;
        for (int i = 0; i < rows; ++i) {
            float p = i == rows - 1 ? 0.85f : (r % 2 ? 0.11f : 0.125f);
            miss *= limits.miss_probability(p, 0.1f);
        }
        assert(1.0f - miss >= limits.probability_floor);
        auto protected_key = limits.slab_key(1, r, 0.30f);
        auto cold_key = limits.slab_key(1, r, std::nextafter(0.30f, 0.0f));
        auto warm_key = limits.slab_key(h.score(r, 2), r + classes, 0.0f);
        assert(cold_key < warm_key && warm_key < protected_key);
        std::printf("%d %d %d %.9g", classes, rows, r, 1.0f - miss);
        for (int visit = 1; visit <= 4; ++visit) {
            h.clock += h.layers;
            bool possible = h.may_admit(r, true);
            h.touch(r, false);
            assert(h.admit(r, true) == (visit == 4));
            assert(possible == (visit == 4));
            std::printf(" %.9g", h.faded(r));
        }
        h.at(VramEviction::Count, r) = VramEviction::bits(4.0f);
        h.clock += 1024 * h.layers;
        h.touch(r, false);
        assert(h.admit(r, true) && h.faded(r) == 3.0f);
        std::printf(" %.9g\n", h.faded(r));
    }
}

int main() {
    const RouterPolicy early{1, 0.85, true}, regular{1, 0.85, false};
    assert(early.can_replace(4.0f, 0.0f));
    assert(!regular.can_replace(4.0f, 2.0f));
    assert(regular.can_replace(2.0f, 2.0f));

    for (int classes : {4, 8})
    for (int rows = 1; rows <= 16; ++rows) check_slabs(classes, rows);

    for (int mode : {0, 1, 2})
    for (bool fits : {false, true})
    for (bool far : {false, true})
    for (int budget : {0, 1, 16})
    for (int space : {0, 1, 8})
    for (float score : {0.2f, 0.84999f, 0.85f, 1.0f}) {
        const auto limits = tiered_moe::prefetch_limits(mode, fits, far, budget);
        for (float survival : {0.0f, 0.12f, 0.72f, 1.0f}) {
            const float weight = limits.row_weight(survival);
            assert(weight == (mode == 2 && fits && survival > 0 ? 1.0f : survival));
        }
        const float adaptive = far ? 0.8f : 0.6f;
        const int candidates = score >= std::max(adaptive, limits.probability_floor) ? 3 : 0;
        const int actual = std::min({candidates, limits.budget, space});
        int expected = 0;
        for (int i = 0; i < 3 && i < space && i < budget; ++i) {
            if (mode == 2 && fits) {
                if (!far && score >= 0.85f && i == 0) ++expected;
            } else if (score >= adaptive) ++expected;
        }
        assert(actual == expected);
    }
}
