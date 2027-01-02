# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Exercise the serial partitioning in the CUDA directory initializers on the host."""

from pathlib import Path
import shutil
import subprocess

import pytest


def test_saturated_layer_returns_spare_slots_to_other_layers(tmp_path):
    cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("C++ compiler unavailable")
    csrc = Path(__file__).resolve().parents[2] / "hyperflare_recipes/components/tiered_moe_kernel/csrc"
    abi = (csrc / "abi_ring.cuh").read_text()
    init = (csrc / "directory_init.cu").read_text()

    # Include the production constants, index helpers, clean-ring sizes and both partitioners.
    # Stop before the first operation on the live host transfer ring. The strings below locate
    # those blocks: if a comment or declaration is reworded there, update it here too.
    constants = "\n".join(
        next(line for line in abi.splitlines() if line.startswith(f"constexpr int {name} ="))
        for name in ("META_HEADER", "MAX_RATES")
    )
    bases = abi[abi.index("__device__ __forceinline__ int64_t& m_vram_base"):abi.index(
        "__device__ __forceinline__ uint64_t slot_byte_off")]
    rings = abi[abi.index("__device__ __forceinline__ int64_t excl_clean_ring"):abi.index(
        "// Exact zero-ABI detector")]
    fixed = init[init.index("// Partition persistent VRAM"):init.index("// Pre-warm VRAM + RAM")]
    start = init.index("// 1. Select VRAM-resident experts")
    variable = init[start:init.index("const uint64_t prev_cookie_gen", start)]
    source = r"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
using std::min;
using std::max;
#define __device__
#define __forceinline__ inline
""" + constants + "\n" + bases + rings + r"""
int main() {
    constexpr int L = 2, E = 32, num_rates = 2, total_exp = L * E;
    int64_t dir_meta[META_HEADER + 4 * L * (1 + num_rates)]{};
    float layer_weights[L] = {1000, 1};
    const bool full_resident = false;
    {
        const int64_t persist_vram = 52, total_ram = 0;
""" + fixed + r"""
        assert(m_vram_base(dir_meta, 0) == 0 && m_vram_cap(dir_meta, 0) == E);
        assert(m_vram_base(dir_meta, 1) == E && m_vram_cap(dir_meta, 1) == 20);
        assert(v_cur == persist_vram && r_cur == 0);
    }

    constexpr int64_t page = 4096, max_slab = 2 * page;
    constexpr int64_t rate_bytes[] = {page, max_slab};
    constexpr uint64_t total_model_bytes = 96 * page;
    constexpr int64_t bypass_cap = 4, max_vram_slots = total_exp, max_ram_slots = total_exp;
    int32_t priority_order[total_exp], expert_rate_all[total_exp];
    for (int i = 0; i < total_exp; ++i) {
        priority_order[i] = E - 1 - i % E;
        expert_rate_all[i] = i % 2;
    }
    for (uint64_t host_pages : {0, 12, 88, 96}) {
        std::fill_n(dir_meta, sizeof(dir_meta) / sizeof(*dir_meta), 0);
        int32_t admit_score[total_exp]{};
        int64_t vram_slot_byte_off[total_exp]{}, ram_slot_byte_off[total_exp]{};
        const uint64_t persist_vram_bytes = 76 * page;
        const uint64_t host_pool_bytes = host_pages * page;
""" + variable + r"""
        // The first layer takes 48 pages. Nine pairs fit in 27 of the
        // remaining 28. Skip the two-page expert to fill the last page.
        assert(m_vram_base(dir_meta, 0) == 0 && m_vram_cap(dir_meta, 0) == E);
        assert(m_vram_base(dir_meta, 1) == E && m_vram_cap(dir_meta, 1) == 19);
        assert(m_r_vram_cap(dir_meta, L, num_rates, 1, 0) == 10);
        assert(m_r_vram_cap(dir_meta, L, num_rates, 1, 1) == 9);
        assert(vram_used_bytes == persist_vram_bytes && bypass_base == 51);
        assert(total_vram == 55 && vram_slot_byte_off[bypass_base] == 76 * page);
        assert(v_byte_cur == 84 * page);
        assert(m_ram_base(dir_meta, 0) == 0 && m_ram_base(dir_meta, 1) == m_ram_cap(dir_meta, 0));
        assert(r_byte_cur == host_pool_bytes && ram_used_bytes == host_pool_bytes);
        assert(total_ram_slots == r_slot_cur && total_ram_slots <= max_ram_slots);
        for (int i = 1; i < r_slot_cur; ++i) assert(ram_slot_byte_off[i] > ram_slot_byte_off[i - 1]);
        for (int i = 1; i < total_vram; ++i) assert(vram_slot_byte_off[i] > vram_slot_byte_off[i - 1]);
        for (int i = 0; i < total_exp; ++i) {
            if (!ram_inclusive) assert(admit_score[i] != 3);
            if (ram_inclusive && (admit_score[i] & 2)) assert(admit_score[i] == 3);
        }
    }

    // Equal weights can also fill a layer whose experts are all small. The first
    // layer needs 32 of its 44 pages and leaves room for six more two-page experts.
    {
        float layer_weights[L] = {1, 1};
        for (int i = 0; i < total_exp; ++i) expert_rate_all[i] = i / E;
        std::fill_n(dir_meta, sizeof(dir_meta) / sizeof(*dir_meta), 0);
        int32_t admit_score[total_exp]{};
        int64_t vram_slot_byte_off[total_exp]{}, ram_slot_byte_off[total_exp]{};
        const uint64_t persist_vram_bytes = 88 * page, host_pool_bytes = 0;
""" + variable + r"""
        assert(m_vram_cap(dir_meta, 0) == E && m_vram_cap(dir_meta, 1) == 28);
        assert(vram_used_bytes == persist_vram_bytes && total_ram_slots == 0);
    }
}
"""
    path = tmp_path / "partition.cpp"
    path.write_text(source)
    binary = tmp_path / "partition"
    subprocess.run([cxx, "-std=c++17", "-O2", str(path), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
