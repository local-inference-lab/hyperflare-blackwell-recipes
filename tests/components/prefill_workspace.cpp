// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#include "prefill_workspace.cuh"
#include <cassert>
#include <vector>

using tiered_moe::CaptureWindow;
using tiered_moe::PrefillRange;

int main() {
    constexpr unsigned base = 4096;
    CaptureWindow window{base, 2048, 0, 1};
    assert(window.take(512, 1) == reinterpret_cast<void*>(base));
    assert(window.take(1536, 1) == reinterpret_cast<void*>(base + 512));
    assert(!window.failed);
    assert(!window.take(512, 1) && window.failed && window.used == 2048);
    for (size_t bytes : {0, 1, 2049, 4096}) {
        CaptureWindow bad{base, 2048, 0, 0};
        assert(!bad.take(bytes, 0) && bad.failed && bad.used == 0);
    }
    CaptureWindow wrong_device{base, 2048, 0, 1};
    assert(!wrong_device.take(512, 0) && wrong_device.failed);

    constexpr int n = 40 * 384;
    int64_t meta[13] = {40, 384, 0, 6, n, 4, 2};
    int64_t offsets[] = {0, 4096, 12288, 16384, 24576, 32768};
    PrefillRange range{12288, n};
    assert(range.valid(meta, offsets));
    for (auto field : {0, 1, 3, 4, 5, 6, 12}) {
        meta[field] += 1;
        assert(!range.valid(meta, offsets));
        meta[field] -= 1;
    }
    assert(!(PrefillRange{24577, n}.valid(meta, offsets)));
    assert(!range.overlaps(-1, 4, offsets));
    assert(!range.overlaps(4, 4, offsets));
    assert(!range.overlaps(n, 4, offsets));
    assert((PrefillRange{4097, n}.overlaps(1, 4, offsets)));

    // Slots 0 and 1 are owned by a resident and an in-flight load.
    // Slot 2 starts at the exclusive end. Slots 4 and 5 are bypass.
    std::vector<int32_t> resident(n, -1), inflight(n, -1), passing(n, 0);
    std::vector<int32_t> owner(n, 7), global(n, 10), tickets(n, 9);
    std::vector<uint8_t> commands(n, 1), counts(n, 2), unpack(n, 1);
    std::vector<uint64_t> gen(n, 3), used(n, 35), pins(n, 30), cookie(n, 37);
    resident[7] = 0;
    inflight[8] = 1;
    resident[10] = 2;
    inflight[11] = 4;
    passing[11] = 1;
    for (int replay = 0; replay < 3; ++replay) {
        for (int i = n - 1; i >= 0; --i) {
            range.forget(i, meta[5], offsets, resident.data(), inflight.data(), passing.data(),
                         commands.data(), owner.data(), global.data(), gen.data(), used.data(),
                         pins.data(), tickets.data(), cookie.data(), counts.data(), unpack.data());
        }
        assert(resident[7] == -1 && inflight[8] == -1 && !commands[8] && !passing[8]);
        assert(resident[10] == 2 && inflight[11] == 4 && commands[11] && passing[11]);
        for (int s = 0; s < 2; ++s) {
            assert(owner[s] == -1 && global[s] == -1 && tickets[s] == -1);
            assert(!gen[s] && !used[s] && !pins[s] && !cookie[s] && !counts[s] && !unpack[s]);
        }
        for (int s = 2; s < n; ++s) {
            assert(owner[s] == 7 && global[s] == 10 && tickets[s] == 9);
            assert(gen[s] == 3 && used[s] == 35 && pins[s] == 30 && cookie[s] == 37);
            assert(counts[s] == 2 && unpack[s] == 1);
        }
    }

    // The physical order can differ from the directory slot order. Only the
    // byte range decides which retained and pending owners become invalid.
    int64_t scattered[] = {12288, 0, 16384, 4096, 24576, 32768};
    assert(range.valid(meta, scattered));
    for (int s = 0; s < 6; ++s) {
        resident[384 * (1 + s)] = inflight[384 * (1 + s) + 1] = s;
        owner[s] = global[s] = tickets[s] = 2;
        gen[s] = used[s] = pins[s] = cookie[s] = 9;
        counts[s] = unpack[s] = commands[384 * (1 + s) + 1] = 1;
    }
    for (int i = 0; i < n; ++i) {
        range.forget(i, meta[5], scattered, resident.data(), inflight.data(), passing.data(),
                     commands.data(), owner.data(), global.data(), gen.data(), used.data(),
                     pins.data(), tickets.data(), cookie.data(), counts.data(), unpack.data());
    }
    for (int s = 0; s < 6; ++s) {
        const bool cleared = s == 1 || s == 3;
        int expert = 384 * (1 + s);
        assert(resident[expert] == (cleared ? -1 : s));
        assert(inflight[expert + 1] == (cleared ? -1 : s));
        assert(commands[expert + 1] == !cleared);
        assert(tickets[s] == (cleared ? -1 : 2) && cookie[s] == (cleared ? 0 : 9));
        assert(gen[s] == (cleared ? 0 : 9));
    }
}
