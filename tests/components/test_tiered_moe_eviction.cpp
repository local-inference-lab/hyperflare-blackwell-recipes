// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#include "vram_candidate.cuh"
#include "vram_eviction.cuh"

#include <cassert>
#include <cstring>
#include <initializer_list>

using tiered_moe::VramEviction;

static void test_borrowed_slot() {
    constexpr int E = 5, N = 3 * E, base = E, target = base + 2, draft = N - 1;
    int64_t directory[4] = {};
    directory[3] = tiered_moe::draft_candidate(0, base);
    const auto loan = tiered_moe::vram_candidate(directory, -3, 0, 2 * E);
    const auto local = tiered_moe::vram_candidate(directory, 0, 0, base);
    int32_t owner[] = {2}, resident[N] = {}, inflight[N] = {}, bypass[N] = {};
    for (int i = 0; i < N; ++i) resident[i] = inflight[i] = -1;
    resident[target] = 0;
    uint8_t commands[N] = {};
    int32_t state[VramEviction::Planes * N] = {};
    VramEviction policy{state, N, 2, E, 3, 42};
    int old = loan.replace(draft, owner, resident, inflight, bypass, commands);
    policy.relative_to(loan.owner_base).record_demand(old);
    assert(resident[target] == -1 && inflight[target] == -1);
    assert(state[VramEviction::DemandVictims * N + target] == 1);
    assert(owner[0] == draft - base);

    uint64_t visits[1 + 2 * E] = {};
    tiered_moe::DemandWindow window{visits, E};
    assert(window.victim_key(owner[0], true, false) == UINT64_MAX);
    assert(window.victim_key(owner[0], false, true) == UINT64_MAX);
    assert(window.victim_key(owner[0], false, false) == 0);

    inflight[draft] = 0;
    commands[draft] = 1;
    old = local.replace(target, owner, resident, inflight, bypass, commands);
    policy.relative_to(local.owner_base).record_prefetch(old);
    assert(resident[draft] == -1 && inflight[draft] == -1 && commands[draft] == 0);
    assert(state[VramEviction::PrefetchVictims * N + draft] == 1);
    assert(owner[0] == 2);

    resident[target] = 0;
    loan.replace(draft, owner, resident, inflight, bypass, nullptr);
    resident[draft] = 0;
    local.replace(target, owner, resident, inflight, bypass, nullptr);
    assert(resident[draft] == -1 && resident[target] == -1);
}

int main() {
    test_borrowed_slot();
    constexpr int L = 3, E = 5, N = L * E;
    int32_t state[8 * N] = {};
    VramEviction policy{state, N, 1, E, L, 0};
    constexpr uint64_t wrap = 1ULL << 32;
    const uint64_t uses[] = {wrap - 8, wrap - 1, wrap + 2, wrap + 77};
    const int idx = E + 2;
    state[idx] = 7;
    for (uint64_t t : uses) {
        policy.clock = t;
        policy.touch(2, t >= wrap);
        assert(policy.last_touch(2) == t);
    }

    // Sum every historical contribution in double precision, without
    // maintaining a running count or using the implementation's bit encoding.
    for (uint64_t delta : {0ULL, 1ULL, 3072ULL, 6160ULL, 1ULL << 32}) {
        policy.clock = uses[3] + delta;
        double sum = 0;
        for (uint64_t t : uses) sum += std::pow(0.5, double(policy.clock - t) / (1024 * L));
        assert(std::abs(policy.faded(2) - sum) < 1e-6);
        uint32_t raw = policy.score(2, uses[3]) - 2;
        float value;
        std::memcpy(&value, &raw, sizeof(value));
        assert(std::abs(value - (sum + 0.02) / (1 + double(delta) / L)) < 1e-6);
    }

    // A recent burst beats an untouched, younger slot, but not indefinitely.
    policy.clock = wrap + 80;
    assert(policy.score(-1, 100) == 0);
    assert(policy.score(2, 0) == 1 && policy.score(2, 1) == 1);
    assert(policy.score(1, policy.clock) > 1);
    assert(policy.score(1, policy.clock) == policy.score(3, policy.clock + 1));
    assert(policy.score(2, uses[3]) > policy.score(1, policy.clock));
    policy.clock += 1024 * L;
    assert(policy.score(2, uses[3]) < policy.score(1, policy.clock));

    policy.record_demand(2);
    policy.record_prefetch(1);
    policy.record_prefetch(-1);
    assert(state[idx] == 7 && state[4*N + idx] == 4 && state[5*N + idx] == 2);
    assert(state[6*N + idx] == 1 && state[7*N + idx - 1] == 1);
    assert(state[7*N + E - 1] == 0);
    state[6*N + idx] = -1;
    policy.record_demand(2);
    assert(state[6*N + idx] == 0);
    for (int p = 0; p < 8; ++p) assert(state[p*N + 2] == 0 && state[p*N + 2*E + 2] == 0);
    for (int i = 0; i < N; ++i) VramEviction::reset(state, N, i);
    for (int value : state) assert(value == 0);

    // The legacy score of an evicted expert admits it immediately. The
    // decayed policy needs four consecutive visits, because 1 + d + d^2 < 3.
    state[idx] = 2;
    for (int visit = 1; visit <= 4; ++visit) {
        policy.clock += L;
        policy.touch(2, false);
        assert(policy.admit(2, false));
        assert(policy.admit(2, true) == (visit == 4));
    }
    policy.clock += 1024 * L;
    policy.touch(2, false);
    assert(!policy.admit(2, true));

    // Four prior uses at one half-life contribute exactly two. Include the
    // present demand before comparing, even when the integer score is low.
    state[idx] = 1;
    policy.at(VramEviction::Count, 2) = VramEviction::bits(4.0f);
    policy.clock += 1024 * L;
    policy.touch(2, false);
    assert(policy.admit(2, true) && !policy.admit(2, false));

    // The flat directory uses exactly the bounded recency shield.
    VramEviction flat{state, 0, 1, E, L, 9};
    for (int freq = 0; freq <= 20; ++freq) {
        state[idx] = freq;
        flat.touch(2, true);
        flat.record_demand(2);
        flat.record_prefetch(2);
        assert(state[idx] == freq);
        assert(flat.admit(2, false) == (freq >= 2));
        const uint64_t bonus = (freq < 2 ? 0 : freq > 16 ? 14 : freq - 2) * 2 * L;
        assert(flat.score(2, 8) == 8 + bonus);
        assert(flat.score(2, 1) == 1 && flat.score(-1, 8) == 0);
    }
}
