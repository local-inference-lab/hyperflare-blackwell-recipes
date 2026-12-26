// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#include "prefill_workspace.cuh"

#include <cstring>

using namespace tiered_moe;

extern "C" int64_t insert_ring(int64_t end, int64_t slots, int64_t used, int64_t bytes, int64_t* offsets) {
    return insert_staging_ring(end, slots, used, bytes, offsets);
}

extern "C" uint64_t spread(int64_t end, int layers, int experts, int rates, const int32_t* order, const int32_t* rate,
                           const int32_t* placement, const int64_t* bytes, const int64_t* spans, int64_t* offsets) {
    return spread_prefix(end, layers, experts, rates, order, rate, placement, bytes, spans, offsets);
}

extern "C" int valid(int64_t end, int64_t experts, const int64_t* meta, const int64_t* offsets) {
    return PrefillRange{end, experts}.valid(meta, offsets);
}

// Arrays: resident, transfer, passing, owner, global owner, ticket (int32), then
// generation, used, pin, cookie (int64), then commands, count, unpack (uint8).
extern "C" void forget(int64_t end, int64_t experts, int64_t bypass, const int64_t* offsets, int32_t** i, uint64_t** u,
                       uint8_t** b) {
    for (int64_t k = 0; k < experts; ++k) {
        PrefillRange{end, experts}.forget(k, bypass, offsets, i[0], i[1], i[2], b[0], i[3], i[4], u[0], u[1], u[2],
                                          i[5], u[3], b[1], b[2]);
    }
}

extern "C" int take(size_t size, size_t used, const size_t* bytes, const int* devices, int count, size_t* total) {
    CaptureWindow window{4096, size, used, 0, false};
    for (int k = 0; k < count; ++k) {
        void* p = window.take(bytes[k], devices[k]);
        if (p && reinterpret_cast<uintptr_t>(p) + bytes[k] > 4096 + size) return -1;
    }
    *total = window.used;
    return window.failed;
}
