// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <iostream>
#include <vector>

#include "vram_eviction.cuh"

using namespace tiered_moe;

// Strict comparisons in the warp shuffle tree visit equal scores in bit-reversed lane order.
int lane_order(int s) {
    int key = s & ~31;
    for (int i = 0; i < 5; ++i) key |= ((s >> i) & 1) << (4 - i);
    return key;
}

int main() {
    int experts, layers, capacity, enabled;
    if (!(std::cin >> experts >> layers >> capacity >> enabled)) return 1;
    std::vector<int> owners(capacity), slot(experts, -1), admit(experts);
    std::vector<uint64_t> used(capacity), history(2 * experts + 1);
    DemandWindow window{enabled ? history.data() : nullptr, experts};
    for (int s = 0; s < capacity; ++s) {
        int e;
        std::cin >> e;
        owners[s] = e;
        slot[e] = s;
        used[s] = 2 + experts - s;
        admit[e] = ADMIT_THRESHOLD;
    }
    uint64_t clock = experts + 3;
    int rows, pinned, busy, n;
    while (std::cin >> rows >> pinned >> busy >> n) {
        std::vector<int> active(n), misses, evictions;
        std::vector<bool> present(experts);
        for (int& e : active) {
            std::cin >> e;
            present[e] = true;
        }
        clock += layers;
        const bool record = window.records(rows > 0 ? -1 : 0);
        const bool recent = record && use_demand_window(rows, true, experts, n);
        if (record) {
            ++history[0];
            for (int e = 0; e < experts; ++e) window.observe(e, present[e], slot[e], 0);
        }
        if (rows <= 0) continue;
        std::vector<int8_t> counts(n);
        for (int u = 0; u < n; ++u) {
            int e = active[u];
            admit[e] = std::min(ADMIT_MAX_FREQ, admit[e] + 1);
            if (slot[e] >= 0) used[slot[e]] = clock;
            else {
                counts[u] = recent ? window.count(e) : 1;
                misses.push_back(e);
            }
        }
        std::vector<int> arrivals(misses.size());
        for (int u = 0; u < n; ++u) {
            if (counts[u]) arrivals.at(miss_rank(counts.data(), u, n)) = active[u];
        }
        VramEviction eviction{admit.data(), 0, 0, experts, layers, clock};
        for (int e : arrivals) {
            if (!recent && admit[e] < ADMIT_THRESHOLD) continue;
            uint64_t best = UINT64_MAX;
            int victim = -1;
            for (int s = 0; s < capacity; ++s) {
                int old = owners[s];
                bool pin = s == pinned || used[s] == clock;
                uint64_t key = recent ? window.victim_key(old, pin, s == busy)
                    : (pin || s == busy ? UINT64_MAX : eviction.score(old, used[s]));
                if (key < best || (key == best && victim >= 0 && lane_order(s) < lane_order(victim))) {
                    best = key;
                    victim = s;
                }
            }
            if (victim < 0 || (recent && !window.improves(e, best))) continue;
            int old = owners[victim];
            evictions.push_back(old);
            admit[e] = admit[old] = ADMIT_THRESHOLD;
            slot[old] = -1;
            slot[e] = victim;
            owners[victim] = e;
            used[victim] = clock;
        }
        for (int e : misses) std::cout << e << ' ';
        std::cout << "| ";
        for (int e : evictions) std::cout << e << ' ';
        std::cout << '\n';
    }
}
