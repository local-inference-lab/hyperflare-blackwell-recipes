// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
#include "arrival_bind.cuh"
#include "routes.cuh"
#include <algorithm>
#include <cassert>
#include <random>
#include <vector>

using namespace tiered_moe::arrivals;

struct Reader {
    bool device_words;
    uint64_t completion(const uint64_t* p, bool dev) const {
        assert(dev == device_words);
        return *p;
    }
    uint32_t worker_state(const uint32_t* p) const { return *p; }
};

// Reconstruct the expected list from expert occurrences, independent of
// ballot layout. Padding and invalid experts must not consume tickets.
static void check_lists() {
    constexpr int experts = 384;
    std::mt19937 random(1214);
    for (int rows = 1; rows <= 64; ++rows) {
        const int routes = rows * 6, words = (routes + 31) / 32;
        for (int mode = 0; mode < 12; ++mode) {
            int ids[384], rate[experts], list[experts];
            trellis::Tile staged[384];
            trellis::PassTile tiles[384];
            trellis::TileLists<384> masks{};
            std::vector<int> occurrences[experts], leaders[2];
            int ordinal[384];
            for (int e = 0; e < experts; ++e) {
                rate[e] = mode >= 10 ? 2 : random() % 4;
                list[e] = mode >= 10 ? mode - 10 : mode < 2 ? mode : random() % 2;
            }
            for (int r = 0; r < routes; ++r) {
                int e;
                if (mode >= 10) {
                    // Equal rates, four through eight hits per expert. Only
                    // the resident list should reorder the four-hit tile.
                    const int k = r % 6;
                    e = k < 5 && r / 6 < 4 + k ? k : -1;
                } else {
                    e = mode < 2 ? r : mode == 2 ? -1 : mode == 3 ? 383 :
                        mode == 4 ? int(random() % 7) : int(random() % 416) - 16;
                }
                ids[r] = e;
                if (unsigned(e) < experts) {
                    ordinal[r] = int(occurrences[e].size());
                    if (ordinal[r] % 8 == 0)
                        leaders[list[e]].push_back(r);
                    occurrences[e].push_back(r);
                }
            }
            for (int r = 0; r < words * 32; ++r) {
                trellis::collect_route(ids, routes, experts, r, staged);
                trellis::collect_route(ids, routes, experts, r, tiles);
                if (r >= routes)
                    continue;
                int e = ids[r];
                if (unsigned(e) >= experts) {
                    assert(staged[r].route[0] == -1 && tiles[r].route[0] == -1);
                    continue;
                }
                assert((staged[r].route[0] >= 0) == (ordinal[r] % 4 == 0));
                assert((tiles[r].route[0] >= 0) == (ordinal[r] % 8 == 0));
                if (ordinal[r] % 4 == 0)
                    for (int j = 0; j < 4; ++j) {
                        int i = ordinal[r] + j;
                        assert(staged[r].route[j] == (i < int(occurrences[e].size()) ? occurrences[e][i] : -1));
                    }
                if (tiles[r].route[0] < 0)
                    continue;
                int key = masks.priority(list[e], rate[e], tiles[r]);
                masks.mask[list[e]][key][r / 32] |= 1u << (r % 32);
            }
            for (int p = 0; p < 2; ++p) {
                auto& expected = leaders[p];
                auto wide = [&](int r) { return int(occurrences[ids[r]].size()) - ordinal[r] > 4; };
                std::stable_sort(expected.begin(), expected.end(), [&](int a, int b) {
                    if (rate[ids[a]] != rate[ids[b]])
                        return rate[ids[a]] > rate[ids[b]];
                    return !p && wide(a) && !wide(b);
                });
                assert(masks.rank(p, -1, 0, words) == int(expected.size()));
                for (int i = 0; i < int(expected.size()); ++i) {
                    int r = expected[i], e = ids[r];
                    assert(masks.rank(p, masks.priority(p, rate[e], tiles[r]), r, words) == i);
                    auto& group = occurrences[e];
                    auto pos = std::find(group.begin(), group.end(), r);
                    for (int j = 0; j < 8; ++j)
                        assert(tiles[r].route[j] == (group.end() - pos > j ? pos[j] : -1));
                    // Live lanes must match the staged input planes; padded
                    // lanes must use the leader even in the second set.
                    for (int set = 0; set <= int(wide(r)); ++set)
                        for (int lane = 0; lane < 32; ++lane) {
                            int j = 4 * set + lane / 8;
                            int source = group.end() - pos > j ? pos[j] : r;
                            int plane = (lane / 4) % 2;
                            assert((trellis::input_plane<false, 6>(tiles[r], lane, set) == 2 * (source / 6) + plane));
                            assert((trellis::input_plane<true, 6>(tiles[r], lane, set) == 2 * source + plane));
                        }
                }
            }
        }
    }
}

int main() {
    check_lists();
    constexpr int64_t offset = (1LL << 35) + 16, size = 12288, pool = offset + size;
    uint64_t words[17]{};
    uint32_t running = 1;
    int64_t w13[2]{}, w2 = 0;
    // Rotate through both priority queues. No word outside the group may count.
    for (int cap = 2; cap <= 17; ++cap) {
        for (int base = 0; base < cap; ++base) {
            const int origin = base < cap / 2 ? 0 : cap / 2;
            const int len = origin == 0 ? cap / 2 : cap - origin;
            for (int cmds = 0; cmds <= len; ++cmds) {
                for (bool dev : {false, true}) {
                    const Reader read{dev};
                    int64_t row[stride]{invalid};
                    bind(row, w13, &w2, offset, size, pool, false, base, 13, cmds, cap, words, &running, dev);
                    assert(w13[0] == offset / 4 && w13[1] == offset / 4 + 1024 && w2 == offset / 4 + 2048);
                    std::fill_n(words, cap, UINT64_MAX);
                    for (int k = 0; k < std::max(cmds, 1); ++k) {
                        words[origin + (base - origin + k) % len] = 13;
                    }
                    assert(poll(row, true, read) == 1);
                    for (int k = 0; k < std::max(cmds, 1); ++k) {
                        auto& value = words[origin + (base - origin + k) % len];
                        value = 12;
                        assert(poll(row, true, read) == 0);
                        assert(poll<true>(row, true, read, true) == 0);
                        if (dev && cmds == 2) {
                            row[state] = split_device;
                            assert(poll<true>(row, true, read, true) == (k == 1));
                            assert(poll<true>(row, true, read) == 0);
                            value = (1ULL << 63) | 13;
                            assert(poll<true>(row, true, read) == -1);
                            row[state] = device;
                            value = 12;
                        }
                        running = 0;
                        assert(poll(row, true, read) == -1);
                        assert(poll(row, false, read) == 0);
                        running = 1;
                        value = (1ULL << 63) | 13;
                        assert(poll(row, false, read) == -1);
                        value = 14;
                        assert(poll(row, true, read) == 1);
                    }
                }
            }
        }
    }

    int64_t hit[stride]{invalid};
    bind(hit, w13, &w2, offset, size, pool, false, -1, 0, 0, 0, nullptr, nullptr, false);
    assert(poll(hit, true, Reader{false}) == 1);
    auto reject = [&](int64_t off, int64_t bytes, bool raw, int slot, int64_t ticket, int n) {
        int64_t row[stride]{invalid};
        w13[0] = w13[1] = w2 = 0;
        bind(row, w13, &w2, off, bytes, pool, raw, slot, ticket, n, 7, words, &running, true);
        assert(poll(row, true, Reader{true}) == -1);
        assert(!w13[0] && !w13[1] && !w2);
    };
    reject(offset, size, true, -1, 0, 0);
    reject(offset, size, true, 1, 2, 1);
    reject(offset + 4, size, false, -1, 0, 0);
    reject(offset - 1, size, false, -1, 0, 0);
    reject(offset, size - 4, false, -1, 0, 0);
    reject(offset, size, false, 7, 1, 1);
    reject(offset, size, false, 0, 0, 1);
    reject(offset, size, false, 2, 1, 4);
    reject(offset, size, false, 6, 1, 5);

    const uint8_t unpack[] = {0, 1}, format[] = {0, 1};
    assert(canonical(true, 0, -1, unpack, nullptr, 2, 0));
    assert(!canonical(true, 1, 1, unpack, format, 2, 2));
    assert(!canonical(true, -1, 1, unpack, format, 2, 2));
    assert(!canonical(false, 0, -1, unpack, format, 2, 2));
    assert(!canonical(false, 0, 0, unpack, format, 2, 2));
    assert(!canonical(false, 1, 1, unpack, format, 2, 2));
    assert(canonical(false, -1, 1, unpack, format, 2, 2));
}
