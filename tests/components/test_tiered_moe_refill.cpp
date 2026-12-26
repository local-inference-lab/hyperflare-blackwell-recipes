// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#include "refill.cuh"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <initializer_list>

using namespace tiered_moe;

static void check_target_clock() {
    int64_t meta[META_HEADER + 41 * 4] = {};
    meta[0] = 40;
    assert(EvictionSweep::read(meta).visits == 40);
    meta[0] = 41;
    auto* tail = meta + META_HEADER + 40 * 4;
    tail[0] = NO_VRAM_VICTIMS;
    assert(EvictionSweep::read(meta).visits == 41);
    tail[0] = -1000;
    tail[1] = 128;
    assert(EvictionSweep::read(meta).visits == 41);  // Borrowed slots need pins.
    tail[1] = 0;
    const auto sweep = EvictionSweep::read(meta);
    assert(sweep.layers == 41 && sweep.visits == 40);

    // A target used four times reaches the admission boundary exactly on
    // its next touch after one half-life. Extra draft waves must not age it.
    for (int waves : {0, 3, 21}) {
        int32_t state[VramEviction::Planes * 41] = {};
        VramEviction h{state, sweep.layers, 0, 1, sweep.visits, 387};
        for (int i = 0; i < 4; ++i) h.touch(0, true);
        const RefillCandidate c{h.clock, 0, h.faded(0)};
        for (int round = 0; round < 1024; ++round) {
            for (int l = 1; l < 40; ++l) h.clock += !sweep.fixed_draft(l);
            for (int i = 0; i < waves; ++i) h.clock += !sweep.fixed_draft(40);
            if (!round) assert(c.rank(h, 0, -1, -1, false, true) != UINT64_MAX);
            h.clock += !sweep.fixed_draft(0);
            assert(c.rank(h, 0, -1, -1, false, true) == UINT64_MAX);
        }
        assert(h.clock - c.stamp == 40960 && h.faded(0) == 2.0f);
        assert(!h.admit(0, true));
        h.touch(0, false);
        assert(h.admit(0, true) && h.faded(0) == 3.0f);
        assert(h.at(VramEviction::Demands, 0) == 5 && h.at(VramEviction::Ready, 0) == 4);
    }
}

static void check_saved_victims() {
    int32_t state[VramEviction::Planes * 2] = {};
    VramEviction history{state, 2, 0, 2, 40, 1024};
    for (int i = 0; i < 3; ++i) {
        history.touch(0, false);
        history.clock += 40;
    }
    assert(!history.admit(0, true));  // Three spaced visits have faded below three.
    history.touch(0, false);
    assert(history.admit(0, true));
    assert(SavedVictims::priority(history, 0, history.clock, 0.30f) == UINT32_MAX);
    assert(SavedVictims::priority(history, 0, history.clock, 0.29f) == history.score(0, history.clock));
    assert(SavedVictims::priority(history, 1, 1, 0.1f) == 1);
    SlabVictim victim{5, 1, 17};
    for (int faults = 0; faults < 32; ++faults) {
        bool safe = victim.matches(1 - (faults & 1), 17 + (faults & 2), 12 + (faults & 4), 12,
                                   faults & 8 ? 0 : -1, faults & 16);
        assert(safe == !faults);
    }
    RefillCandidate c{history.clock, 0, history.faded(0)};
    auto rank = [&](int j) { return c.rank(history, j, -1, -1, true, true); };
    assert(rank(0) < rank(256) && rank(768) < rank(1));
    assert(c.rank(history, 0, 3, -1, true, true) == UINT64_MAX);
    assert(c.rank(history, 0, -1, 3, true, true) == UINT64_MAX);
    assert(c.worth(history) == history.score(0, history.clock));
    history.clock += 40;
    assert(rank(0) == UINT64_MAX);
    assert(RefillRing::available_bytes(8, 2800, 0) == 77134986);
    assert(RefillRing::available_bytes(9, 2800, 0) == 44077134);
    assert(RefillRing::available_bytes(1, 2800, 1) == 76134986);
    assert(RefillRing::available_bytes(1, 2800, 12000000) == 70134986);
    assert(RefillRing::available_bytes(1, 2800, 83000000) == 0);
}

static void check_lane_selection() {
    constexpr int size = RefillRing::capacity;
    int32_t state[VramEviction::Planes * size] = {};
    VramEviction history{state, size, 0, size, 40, 500};
    for (int i = 0; i < size; ++i) history.touch(i, false);
    for (int n = 0; n <= size; ++n) {
        RefillLane lanes[RefillLane::threads]{};
        uint64_t sorted[size];
        for (int j = 0; j < n; ++j) {
            const float count = n % 2 ? 1.0f : 0.125f * (1 + (j * 37 + n) % 13);
            const RefillCandidate c{history.clock, j, count};
            const int slot = (j + n) % 7 ? -1 : 3;
            sorted[j] = c.rank(history, j, slot, -1, false, true);
            lanes[j % RefillLane::threads].offer(j / RefillLane::threads, sorted[j]);
        }
        std::sort(sorted, sorted + n);
        for (int k = 0; k < 16; ++k) {
            RefillLane::Pick winner{0, -1};
            for (int tid = 0; tid < RefillLane::threads; ++tid) {
                const auto pick = lanes[tid].best(tid);
                if (pick.key > winner.key) winner = pick;
            }
            if (k == n || sorted[k] == UINT64_MAX) {
                assert(winner.distance == -1);
                break;
            }
            const int distance = winner.distance;
            assert(distance >= 0 && distance < n);
            const uint32_t order = 4 * (distance % 256) + distance / 256;
            assert(order == uint32_t(sorted[k]));
            assert(winner.key == ~uint32_t(sorted[k] >> 32));
            lanes[distance % RefillLane::threads].remove(distance % RefillLane::threads, distance);
        }
    }
}

static void check_shared_ring(int classes, int rows) {
    int32_t state[VramEviction::Planes * 8] = {};
    VramEviction history{state, classes, 0, classes, 40, 500};
    int64_t meta[10] = {};
    meta[5] = 1;
    meta[6] = 128;
    meta[8] = 129;
    meta[9] = (1ULL << 40) + 129;
    int32_t owner[129] = {}, ticket[129] = {};
    uint8_t unpack[129] = {};
    uint64_t generation[129] = {}, cookie[129] = {}, pin[129] = {}, used[129] = {};
    int64_t budget = RefillRing::window_bytes(rows, 1);
    assert(budget == (rows <= 8 ? 54100 : 30914));
    for (int r = 0; r < classes; ++r) {
        int s = r + 1;
        history.touch(r, false);
        RefillCandidate c{history.clock, r, history.faded(r)};
        uint64_t key = c.rank(history, 0, -1, -1, false);
        assert(key < c.rank(history, 1, -1, -1, false));
        assert(c.worth(history) == history.score(r, history.clock));
        assert(c.rank(history, 0, s, -1, false) == UINT64_MAX);
        assert(c.rank(history, 0, -1, s, false) == UINT64_MAX);
        owner[s] = r;
        ticket[s] = -1;
        cookie[s] = generation[s] = (1ULL << 40) + s;
        pin[s] = used[s] = c.stamp;
        PassingCopy pass{cookie[s], c.stamp, uint64_t(r), s, int16_t(r), true};
        auto hit = [&] {
            return pass.reusable(r, r, meta, history.clock + 1, generation, owner, ticket, unpack, cookie, pin, used);
        };
        assert(hit());
        assert(c.rank(history, 0, -1, -1, hit()) == UINT64_MAX);
        meta[8] += meta[6];
        assert(hit());
        pass.retain = false;
        assert(!hit());
        pass.retain = true;
        ++generation[s];
        assert(!hit());
        ++history.clock;
        history.touch(r, false);
        assert(c.rank(history, 0, -1, -1, false) == UINT64_MAX);
    }
}

int main() {
    check_target_clock();
    check_saved_victims();
    for (int classes : {4, 8})
    for (int rows = 1; rows <= 16; ++rows) check_shared_ring(classes, rows);
    check_lane_selection();
    RefillRing ring{};
    RefillCandidate next;
    assert(!ring.pop(next));
    for (int i = 0; i < 3073; ++i) ring.record({uint64_t(i), i, float(i % 3 + 1)});
    for (int i = 2049; i < 3073; ++i) {
        assert(ring.pop(next));
        assert(next.stamp == uint64_t(i) && next.index == i && next.count == i % 3 + 1);
    }
    assert(!ring.pop(next));
    assert(ring.budget(1, 2800, 12000000, 0) == 8);
    assert(ring.budget(16, 2800, 12000000, 0) == 4);
    assert(ring.budget(1, 2800, 12000000, 7) == 1);
    assert(ring.budget(8, 2800, 12000000, 4) == 0);
    assert(ring.budget(1, 100, 12000000, 0) == 0);

    const uint64_t generation = 2ULL << 40;
    PassingCopy pass{generation + 2, 7, 19, 12, 2, false};
    assert(pass.in_ring(9, 8, 20, generation + 2));
    assert(!pass.in_ring(9, 8, 19, generation + 2));
    assert(!pass.in_ring(9, 8, 28, generation + 2));
    assert(!pass.in_ring(9, 8, 20, generation + 1));
    assert(!pass.in_ring(9, 8, 20, generation * 2));
    assert(!pass.in_ring(8, 8, 20, generation + 2));
    int valid = 0;
    for (int faults = 0; faults < 256; ++faults) {
        bool hit = pass.ready(
            385, 2 + (faults & 1), 385 - (faults & 2), faults & 4 ? 0 : -1, faults & 8,
            pass.cookie + (faults & 16), 7 + (faults & 32), 7 + (faults & 64), faults & 128 ? 7 : 8);
        assert(hit == (faults == 0));
        valid += hit;
    }
    std::printf("wrap=%lu combinations=256 valid=%d\n", ring.first, valid);
    for (int age : {0, 1, 40, 400, 40960, 81920}) {
        VramEviction history{nullptr, 0, 0, 384, 40, 81921};
        RefillCandidate candidate{history.clock - age, 3, 1.75f};
        std::printf("%d %.17g\n", age, candidate.score(history));
    }
}
