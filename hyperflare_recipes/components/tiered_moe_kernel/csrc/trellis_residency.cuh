// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace tiered_moe {

// The byte budget is known only after Helios maps the runtime pools. The tail
// contains one prefix count per rate for each capacity in units of plan[0].
#if defined(__CUDACC__)
__host__ __device__
#endif
inline bool select_trellis_residency(
    const int32_t* plan, int64_t words, const int32_t* rates, const int64_t* sizes,
    int64_t experts, int num_rates, uint64_t device_bytes, uint64_t host_bytes,
    int64_t device_slots, int64_t host_slots, int32_t* mask,
    int64_t& hot_slots, uint64_t& hot_bytes
) {
    if (words <= experts + 1 || plan[0] <= 0 || num_rates < 1) return false;
    const int32_t* ranks = plan + 1;
    const uint64_t rows = static_cast<uint64_t>(words - experts - 1) / num_rates;
    const uint64_t row = device_bytes / static_cast<uint64_t>(plan[0]);
    if (row >= rows) return false;
    const int32_t* counts = ranks + experts + row * num_rates;
    hot_slots = 0;
    hot_bytes = 0;
    for (int64_t i = 0; i < experts; ++i) {
        const int r = rates[i];
        if (r < 0 || r >= num_rates || ranks[i] < 0 || counts[r] < 0 || sizes[r] <= 0) return false;
        const uint64_t bytes = static_cast<uint64_t>(sizes[r]);
        const bool hot = ranks[i] < counts[r];
        if (hot) {
            if (bytes > device_bytes || ++hot_slots > device_slots) return false;
            device_bytes -= bytes;
            hot_bytes += bytes;
        } else {
            if (bytes > host_bytes || --host_slots < 0) return false;
            host_bytes -= bytes;
        }
        mask[i] = hot ? 2 : 0;
    }
    return true;
}

}  // namespace tiered_moe
