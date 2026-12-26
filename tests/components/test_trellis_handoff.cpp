// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#include <cassert>
#include <initializer_list>

#include "stream_ring.cuh"

int main() {
    namespace ring = tiered_moe::stream_ring;

    for (int words = -1; words <= 64; ++words) {
        const int expected = words == 35 ? 32 : words == 19 ? 16 : 0;
        assert(ring::handoff_width(words) == expected);
    }
    for (int width : {48, 64}) {
        const int wave = 384 / width - 1;
        assert(ring::next_layer(18, 40, 4096, wave, width, 384));
        assert(!ring::next_layer(18, 40, 4095, wave, width, 384));
        assert(!ring::next_layer(18, 40, 4096, wave - 1, width, 384));
        assert(!ring::next_layer(39, 40, 8192, wave, width, 384));
        assert(!ring::next_layer(18, 40, 8192, wave, width, 256));

        // The demand cursor advances over dropped predictions too. Count the
        // whole old prefix and every new transfer until the first bank drains.
        for (int kept = 0; kept <= ring::lead; ++kept) {
            const int writes = ring::lead + (2 * width - kept);
            for (int delta = -2; delta <= 2; ++delta) {
                assert(ring::fits_handoff(2 * writes + delta, width, kept) == (delta >= 0));
            }
        }
    }
    assert(ring::same_graph(18, 40, 20));
    assert(!ring::same_graph(19, 40, 20));
    assert(ring::same_graph(20, 40, 20));
    assert(!ring::same_graph(18, 40, 0));
    assert(!ring::same_graph(18, 40, 40));
}
