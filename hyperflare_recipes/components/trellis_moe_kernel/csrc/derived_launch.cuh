// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace trellis {
constexpr int64_t align16(int64_t x) { return (x + 15) & ~15ll; }

// A section has one 16-bit (base, threshold) pair per row and no code plane.
// Both representations use the same 32-group pages and closing offsets.
template <int Rows, int Cols, int Sections> struct Layout {
    static constexpr int rows = Rows, cols = Cols, sections = Sections, cg = Cols / 4;
    static constexpr int groups = Rows / 128 * cg, pages = (groups + 31) / 32, pre = groups + pages;
    static constexpr int64_t size = int64_t(Rows) * Sections;
    static constexpr int64_t code = align16(1024 + size), page = align16(code + size * Cols / 8);
    static constexpr int64_t off = align16(page + 4 * Sections * pages),
                             pos = align16(off + 2 * Sections * pre);
    static constexpr int64_t dpage = align16(1024 + 2 * size), doff = align16(dpage + 4 * Sections * pages);
    static constexpr int64_t entries = align16(doff + 2 * Sections * pre);
    static_assert(Rows % 128 == 0 && Cols % 4 == 0 && groups % 32 != 0);
};

struct ScaleView {
    const uint8_t *data;
    int64_t size;
    uint8_t *out;
    int64_t bytes;
};
cudaError_t read_bank(bool down, int rate, const uint32_t *bank, const int *sections, int n,
                      const uint8_t *src, int64_t bytes, uint16_t *samples, cudaStream_t stream);
cudaError_t count_residuals(bool down, const uint16_t *samples, uint16_t *pairs, uint16_t *exceptions,
                            int *ends, int *used, cudaStream_t stream);
cudaError_t store_residuals(bool down, const uint16_t *samples, const uint16_t *exceptions, int *ends,
                            const int *codes, uint8_t *out, int64_t bytes, int *errors, cudaStream_t stream);
cudaError_t expand_scales(const int *ids, int n, int *active, const int *rates, const int64_t *base13,
                          const int64_t *base2, const uint32_t *pool, int64_t words, const int64_t *mapped,
                          ScaleView up, ScaleView down, cudaStream_t stream);
} // namespace trellis
