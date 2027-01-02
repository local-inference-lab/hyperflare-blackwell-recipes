# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Run the tiled and demand kernels with shared slots on the host, with a simulated copy worker.

The kernels place and replace whole experts by size. The second test uses sizes from a format other than TrellisMX.
"""

from pathlib import Path
import shutil
import subprocess

import pytest

PREAMBLE = r"""
#include <algorithm>
#include <atomic>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <numeric>
#include <random>
#include <set>
#include <thread>
#include <vector>
#define __CUDACC__
using std::max;
using std::min;
#define __device__
#define __host__
#define __global__
#define __forceinline__ inline
#define __shared__ static
#define __restrict__
#define CHECK(x) do { if (!(x)) { std::printf("line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)
constexpr int THREADS = 32;         // stands in for the block's 256 threads
constexpr int SMEM_CAP = 1024, MAX_STAGING_SLOTS = 256;
constexpr uint32_t PRIO_DEMAND = 0;
struct Id { int x; };
thread_local Id threadIdx, blockIdx;
constexpr struct { int x; } blockDim{THREADS};
std::barrier<> block(THREADS);
void __syncthreads() { block.arrive_and_wait(); }
void __syncwarp() { block.arrive_and_wait(); }
int __shfl_down_sync(uint32_t, int value, int distance) {
    static int lanes[THREADS];
    lanes[threadIdx.x] = value;
    block.arrive_and_wait();
    const int taken = threadIdx.x + distance < THREADS ? lanes[threadIdx.x + distance] : value;
    block.arrive_and_wait();
    return taken;
}
// Only an unshared fast path calls these.
uint32_t __match_any_sync(uint32_t, int) { std::abort(); }
uint32_t __ballot_sync(uint32_t, bool) { std::abort(); }
int __ffs(uint32_t) { std::abort(); }
int __popc(uint32_t) { std::abort(); }
int sent = 0;
void __trap() { std::printf("trap after %d copies\n", sent); std::exit(3); }
int atomicOr(int* p, int v) { return __atomic_fetch_or(p, v, __ATOMIC_SEQ_CST); }
struct ControlHeader { uint64_t ring_capacity, completion_slots, cmd_tail, cmd_head, host_pool_bytes; };
uint64_t ld_acquire_sys_u64(const uint64_t* p) { return *p; }
bool is_dev_completions(const ControlHeader*, const uint64_t*) { return true; }
uint64_t* completions_ptr(ControlHeader*, uint64_t* p) { return p; }
void commit_ring_tail(ControlHeader*, uint64_t, uint64_t) {}
"""

WORLD = r"""
constexpr int L = LAYERS, WAVE = WAVE_CAP, KEPT = 6, GARBAGE = -7;
constexpr int64_t SIZES[] = {RATE_BYTES};
constexpr int RATES = std::size(SIZES);
// Experts of each size in each layer. The IDs of a layer are grouped by size.
constexpr int COUNTS[L][RATES] = {EXPERTS};
constexpr int E = std::accumulate(COUNTS[0], COUNTS[0] + RATES, 0);
constexpr int TOP_K = WAVE == 128 ? 8 : RATES > 2 ? 6 : 3, BYPASS = RATES > 2 ? 128 : max(16, WAVE);
constexpr int first_expert(int l, int r) { return std::accumulate(COUNTS[l], COUNTS[l] + r, 0); }
constexpr int kept(int l, int r) { return min(KEPT, COUNTS[l][r] / KEEP_ONE_IN); }
constexpr int persistent_slots() {
    int n = 0;
    for (int l = 0; l < L; ++l) for (int r = 0; r < RATES; ++r) n += kept(l, r);
    return n;
}
constexpr int SLOTS = persistent_slots() + BYPASS;
int64_t dir_meta[16 + 4 * L + 4 * L * RATES];
int32_t vram_slot[L * E], ram_slot[L * E], inflight_slot[L * E], inflight_is_bypass[L * E], inflight_comp[L * E];
int32_t ram_inflight_slot[L * E], ram_inflight_comp[L * E], admit_score[L * E];
uint64_t inflight_cookie[L * E], ram_inflight_cookie[L * E];
int32_t vram_owner[SLOTS], vram_slot_comp[SLOTS], ram_owner[L * E], ram_slot_comp[L * E];
uint64_t vram_last_use[SLOTS], vram_pin_step[SLOTS], vram_slot_cookie[SLOTS], ram_last_use[L * E], ram_slot_cookie[L * E];
int64_t pool_bytes, vram_slot_byte_off[SLOTS], ram_slot_byte_off[L * E], rate_bytes[RATES];
int32_t expert_rate_all[L * E], cold_experts[E], cold_count, wave_slots[2 * WAVE], wave_comp[2 * WAVE], wave_rslots[2 * WAVE];
uint64_t wave_cookies[2 * WAVE], comp[4096], comp_slot_expected[4096];
int64_t layer_w13_base_upload[2 * E], layer_w2_base[E];
ControlHeader control{64, 4096, 0, 0, 1u << 30};

int size_of(int idx) {
    int r = 0;
    while (idx % E >= first_expert(idx / E, r + 1)) ++r;
    return r;
}
int64_t slot_bytes(int s) { return (s + 1 < SLOTS ? vram_slot_byte_off[s + 1] : pool_bytes) - vram_slot_byte_off[s]; }
int content[SLOTS];                 // which expert's bytes each device slot holds
struct Copy { int slot, idx, comp_slot; uint64_t cookie; };
std::vector<Copy> copies;           // sent, not landed
std::set<int> reading;              // slots read by the step in progress
uint64_t next_cookie = 1;

Copy send(int idx, int slot) {
    CHECK(slot >= 0 && slot < SLOTS);
    CHECK(!reading.count(slot));                                          // no kernel of this step reads it
    for (const Copy& c : copies) CHECK(c.slot != slot);                   // no other copy still writes it
    for (int x = 0; x < L * E; ++x) CHECK(vram_slot[x] != slot);          // the old expert is unmapped
    const int64_t bytes = SIZES[size_of(idx)];
    CHECK(slot < SLOTS - BYPASS ? slot_bytes(slot) == bytes : slot_bytes(slot) >= bytes);  // the copy stays in its slot
    Copy c{slot, idx, int(next_cookie % 4096), next_cookie};
    ++next_cookie;
    content[slot] = GARBAGE;
    copies.push_back(c);
    return c;
}
bool land(int comp_slot, uint64_t cookie) {
    for (size_t i = 0; i < copies.size(); ++i) if (copies[i].comp_slot == comp_slot && copies[i].cookie == cookie) {
        const Copy c = copies[i];
        copies.erase(copies.begin() + i);
        content[c.slot] = c.idx;
        comp[comp_slot] = cookie;
        return true;
    }
    return comp[comp_slot] >= cookie;
}
std::atomic_flag worker = ATOMIC_FLAG_INIT;
bool slot_group_done(const uint64_t* done, uint32_t, int32_t base, uint8_t, uint64_t cookie, bool) {
    return base < 0 || done[base] >= cookie;
}
bool wait_cookie_group(ControlHeader*, uint64_t*, uint32_t, uint32_t base, uint8_t, uint64_t cookie, bool) {
    while (worker.test_and_set()) {}
    const bool ok = land(int(base), cookie);
    worker.clear();
    return ok;
}
template <class... A> bool submit_expert_disk_to_dev(A&&...) { CHECK(!"every expert has a host copy"); return false; }
bool submit_expert_host_to_dev(ControlHeader*, uint64_t, uint64_t*, uint32_t, bool, uint64_t*, uint64_t&, uint64_t&, int64_t*,
                               CanonicalAtomConfig, int idx, int32_t rslot, int32_t slot, int64_t, uint32_t, uint64_t, bool,
                               uint8_t*, uint8_t*, uint32_t& cslot, uint64_t& cookie, uint8_t& n_cmds,
                               const int64_t*, const int64_t*, const int32_t*, const int64_t*) {
    CHECK(rslot == ram_slot[idx]);
    const Copy c = send(idx, slot);
    cslot = uint32_t(c.comp_slot); cookie = c.cookie; n_cmds = 1;
    ++sent;
    return true;
}
"""

DRIVER = r"""
template <class F> void launch(F kernel) {
    std::vector<std::thread> threads;
    for (int t = 0; t < THREADS; ++t) threads.emplace_back([&, t] { threadIdx.x = t; blockIdx.x = 0; kernel(); });
    for (auto& t : threads) t.join();
}
// No expert may be findable in a slot that doesn't hold all of its bytes.
void check_directory() {
    for (int x = 0; x < L * E; ++x) if (vram_slot[x] >= 0) {
        CHECK(content[vram_slot[x]] == x);
        CHECK(vram_owner[vram_slot[x]] == x);
    }
}
void reset() {
    for (int x = 0; x < L * E; ++x) {
        vram_slot[x] = inflight_slot[x] = ram_inflight_slot[x] = ram_slot_comp[x] = -1;
        inflight_is_bypass[x] = admit_score[x] = 0;
        ram_slot[x] = x; ram_owner[x] = x % E; ram_last_use[x] = 0;
        expert_rate_all[x] = size_of(x);
    }
    std::fill(std::begin(comp), std::end(comp), 0);
    copies.clear(); reading.clear();
    sent = 0;
    dir_meta[0] = L; dir_meta[1] = E; dir_meta[3] = SLOTS; dir_meta[4] = L * E;
    dir_meta[5] = SLOTS - BYPASS; dir_meta[6] = BYPASS; dir_meta[7] = E + 3; dir_meta[12] = 0;
    std::copy(std::begin(SIZES), std::end(SIZES), rate_bytes);
    pool_bytes = 0;
    int s = 0;
    auto add_slot = [&](int64_t bytes) {
        vram_owner[s] = vram_slot_comp[s] = -1; vram_last_use[s] = vram_pin_step[s] = 0; content[s] = GARBAGE;
        vram_slot_byte_off[s++] = pool_bytes;
        pool_bytes += bytes;
    };
    for (int l = 0; l < L; ++l) {
        m_vram_base(dir_meta, l) = s;
        for (int r = 0; r < RATES; ++r) {
            m_r_vram_base(dir_meta, L, RATES, l, r) = s; m_r_vram_cap(dir_meta, L, RATES, l, r) = kept(l, r);
            for (int k = 0; k < kept(l, r); ++k) {
                const int x = l * E + first_expert(l, r) + k, slot = s;
                add_slot(SIZES[r]);
                vram_slot[x] = slot; content[slot] = x;
                vram_owner[slot] = x % E; vram_last_use[slot] = 2; admit_score[x] = ADMIT_THRESHOLD;
            }
        }
        m_vram_cap(dir_meta, l) = s - m_vram_base(dir_meta, l);
    }
    while (s < SLOTS) add_slot(SIZES[RATES - 1]);
    expert_pool::initialize(dir_meta, RATES, WAVE, 0, vram_slot, ram_slot, vram_owner, ram_owner, admit_score, vram_last_use);
    CHECK(expert_pool::active(dir_meta, vram_last_use));
}
// One tiled step. Returns the number of copies it sent.
int step(int layer, const std::vector<int>& routes) {
    const int rows = int(routes.size()) / TOP_K, before = sent;
    std::vector<float> weights(routes.size(), 1.f), w0(routes.size()), ww(routes.size());
    std::vector<int32_t> p0(routes.size()), wi(routes.size());
    std::vector<int> seen(routes.size());
    CanonicalAtomConfig atoms{0, 0, 0};
    for (int e : routes) if (e >= 0 && vram_slot[layer * E + e] >= 0) reading.insert(vram_slot[layer * E + e]);
    auto use = [&](const std::vector<int32_t>& ids) {
        for (size_t i = 0; i < ids.size(); ++i) if (ids[i] >= 0) {
            const int e = ids[i];
            CHECK(e == routes[i]);
            ++seen[i];
            int slot = -1;
            for (int s = 0; s < SLOTS; ++s) if (vram_slot_byte_off[s] == layer_w13_base_upload[2 * e] * 4) slot = s;
            CHECK(slot >= 0 && content[slot] == layer * E + e);
            reading.insert(slot);
        }
    };
    launch([&] { tiered_moe_trellis_tiled_plan_kernel(
        reinterpret_cast<uint8_t*>(&control), comp, dir_meta, vram_slot, ram_slot, inflight_slot, inflight_is_bypass, inflight_comp,
        inflight_cookie, ram_inflight_slot, ram_inflight_comp, ram_inflight_cookie, admit_score, vram_owner, vram_last_use,
        vram_pin_step, vram_slot_comp, vram_slot_cookie, ram_owner, ram_last_use, ram_slot_comp, ram_slot_cookie,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, comp_slot_expected, routes.data(), weights.data(), nullptr,
        p0.data(), w0.data(), cold_experts, &cold_count, wave_slots, wave_comp, wave_cookies, wave_rslots, nullptr,
        vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes, layer_w13_base_upload, layer_w2_base,
        layer, E, rows, TOP_K, WAVE, atoms); });
    check_directory();
    use(p0);
    int32_t active_flag, active_count, active_ids[WAVE], gather[WAVE];
    for (int w = 0; w * WAVE < min(E, int(routes.size())); ++w) {
        // The stream ran the previous wave before this kernel, so its bypass slots may be written again. Kept slots may not.
        for (auto it = reading.begin(); it != reading.end();) it = *it >= SLOTS - BYPASS ? reading.erase(it) : std::next(it);
        launch([&] { tiered_moe_trellis_tiled_wave_prepare_kernel(
            reinterpret_cast<uint8_t*>(&control), comp, dir_meta, vram_slot, ram_slot, inflight_slot, inflight_is_bypass,
            vram_owner, vram_last_use, vram_pin_step, vram_slot_comp, vram_slot_cookie, ram_last_use, ram_slot_comp,
            ram_slot_cookie, nullptr, nullptr, nullptr, nullptr, nullptr, comp_slot_expected, routes.data(), weights.data(), nullptr,
            wi.data(), ww.data(), &active_flag, &active_count, active_ids, gather, cold_experts, &cold_count,
            wave_slots, wave_comp, wave_cookies, wave_rslots, nullptr, vram_slot_byte_off, ram_slot_byte_off,
            expert_rate_all, rate_bytes, layer_w13_base_upload, layer_w2_base, layer, E, rows, TOP_K, w, WAVE, atoms); });
        check_directory();
        use(wi);
    }
    for (size_t i = 0; i < routes.size(); ++i) CHECK(seen[i] == (routes[i] >= 0));
    reading.clear();
    return sent - before;
}

// One decode step of at most eight rows. It copies every miss before any expert runs.
int demand_step(int layer, const std::vector<int>& routes) {
    const int before = sent;
    std::vector<float> weights(routes.size(), 1.f), out_weights(routes.size());
    std::vector<int32_t> ids(routes.size());
    int32_t count, active[128], slots[128], tickets[128];
    uint64_t cookies[128];
    for (int e : routes) if (vram_slot[layer * E + e] >= 0) reading.insert(vram_slot[layer * E + e]);
    launch([&] { tiered_moe_demand_and_remap_kernel(
        reinterpret_cast<uint8_t*>(&control), comp, dir_meta, vram_slot, ram_slot, inflight_slot, inflight_is_bypass, inflight_comp,
        inflight_cookie, ram_inflight_slot, ram_inflight_comp, ram_inflight_cookie, admit_score, vram_owner, vram_last_use,
        vram_pin_step, vram_slot_comp, vram_slot_cookie, ram_owner, ram_last_use, ram_slot_comp, ram_slot_cookie,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, comp_slot_expected, routes.data(), weights.data(), nullptr,
        ids.data(), out_weights.data(), &count, active, slots, tickets, cookies, nullptr,
        layer, E, int(routes.size()) / TOP_K, TOP_K, 128, -1, -1, 0, CanonicalAtomConfig{0, 0, 0},
        vram_slot_byte_off, ram_slot_byte_off, expert_rate_all, rate_bytes, RATES, 1); });
    check_directory();
    CHECK(ids == routes);
    CHECK(count == int(std::set<int>(routes.begin(), routes.end()).size()));
    for (int u = 0; u < count; ++u) CHECK(tickets[u] == -1 && content[slots[u]] == layer * E + active[u]);
    reading.clear();
    return sent - before;
}

int main(int argc, char**) {
    if (WAVE == 128) {
        // Each of 16 rows misses on eight distinct experts. Use the last bypass slot.
        reset();
        if (argc > 1) --dir_meta[6];
        std::vector<int> routes;
        for (int i = 0; i < WAVE; ++i) routes.push_back(KEPT + i);
        CHECK(step(0, routes) == WAVE);
        CHECK(cold_count == WAVE);
        CHECK(wave_slots[WAVE - 1] == SLOTS - 1);
        return 0;
    }
    std::mt19937 rng(7);
    auto pick = [&](int n) { return int(rng() % n); };
    if (RATES > 2) {
        // Ask for every size. A few experts of each size are in demand and the set changes every 50 steps.
        reset();
        int total[RATES] = {}, slots[RATES] = {}, moved[RATES] = {}, kept_copies[RATES] = {}, temporary[RATES] = {};
        for (int l = 0; l < L; ++l) for (int r = 0; r < RATES; ++r) total[r] += COUNTS[l][r], slots[r] += kept(l, r);
        for (int i = 0; i < 300; ++i) {
            const int l = i % L, rows = i / L % 2 ? 1 + pick(8) : 9 + pick(13);
            std::vector<int> routes, before(vram_owner, vram_owner + SLOTS - BYPASS);
            for (int n = rows * TOP_K; n > 0; --n) {
                int r = pick(RATES);
                while (!COUNTS[l][r]) r = pick(RATES);
                const int hot = min(COUNTS[l][r], 8);
                routes.push_back(first_expert(l, r) + (pick(4) ? (pick(hot) + i / 50 * 8) % COUNTS[l][r] : pick(COUNTS[l][r])));
            }
            std::set<int> missing;
            for (int e : routes) if (vram_slot[l * E + e] < 0) missing.insert(l * E + e);
            CHECK((rows > 8 ? step : demand_step)(l, routes) == int(missing.size()));
            for (int x : missing) ++(vram_slot[x] >= 0 ? kept_copies : temporary)[size_of(x)];
            for (size_t slot = 0; slot < before.size(); ++slot) moved[size_of(before[slot])] += before[slot] / E != vram_owner[slot] / E;
        }
        for (int r = 0; r < RATES; ++r) {
            std::printf("%lld bytes: %d experts, %d slots, %d copies kept, %d temporary, %d moves between layers\n",
                        (long long)SIZES[r], total[r], slots[r], kept_copies[r], temporary[r], moved[r]);
            int layers = 0;
            for (int l = 0; l < L; ++l) layers += COUNTS[l][r] > 0;
            CHECK(slots[r] ? kept_copies[r] > 0 : !kept_copies[r] && temporary[r] > 0);
            CHECK(!slots[r] || layers == 1 || moved[r] > 0);
        }
        return 0;
    }

    // A missing expert becomes resident with its one copy.
    reset();
    const std::vector<int> missing{10, 11, 12};
    CHECK(step(0, missing) == 3);
    CHECK(step(0, missing) == 0);

    // When the step itself uses every slot of a size, misses go through the bypass ring.
    if (L == 1) {
        reset();
        const std::vector<int> all{0, 1, 2, 3, 4, 5, 6, 7, 8};
        for (int i = 0; i < 4; ++i) CHECK(step(0, all) == 3);
        for (int e = 0; e < KEPT; ++e) CHECK(vram_slot[e] >= 0);
    }

    // Long prompt steps leave the resident set alone.
    if (WAVE * 2 <= BYPASS) {
        reset();
        std::vector<int> before(vram_slot, vram_slot + L * E), routes;
        for (int i = 0; i < 65 * TOP_K; ++i) routes.push_back(8 + i % 6);
        for (int i = 0; i < 3; ++i) CHECK(step(L - 1, routes) == 6);
        CHECK(std::equal(before.begin(), before.end(), vram_slot));
    }

    // Random steps. Every check above runs on each copy and each launch.
    reset();
    for (int i = 0; i < 400; ++i) {
        std::vector<int> routes;
        for (int n = (1 + pick(5)) * TOP_K; n > 0; --n) routes.push_back(pick(10) == 0 ? -1 : (pick(4) ? pick(E / 4) * 2 + (i / 100) % 2 : pick(E)));
        step(i % L, routes);
    }
    std::puts("ok");
}
"""


def _between(text: str, start: str, end: str) -> str:
    return text[text.index(start):text.index(end, text.index(start))]


def _build(tmp_path, wave_cap, sizes, experts, keep_one_in=2):
    cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("C++ compiler unavailable")
    csrc = Path(__file__).resolve().parents[2] / "hyperflare_recipes/components/tiered_moe_kernel/csrc"
    abi, planner = (csrc / "abi_ring.cuh").read_text(), (csrc / "prefill_planner.cu").read_text()
    demand = (csrc / "demand_and_wait.cu").read_text()
    # The strings below locate the production code. If a declaration is reworded there, update it here.
    directory = _between(abi, "constexpr int META_HEADER", "// Partition completion_slots")
    atoms = _between(abi, "constexpr uint8_t RAM_FMT_RAW", "__device__ __forceinline__ bool comp_group_ready(")
    kernels = _between(planner, "// ==================== TrellisMX P8 Resident-First",
                       "__global__ void tiered_moe_add_bf16_if_active_kernel(")
    # With shared slots the demand kernel returns before its per-layer phases.
    kernels += _between(demand, "__global__ void tiered_moe_demand_and_remap_kernel(", "    // Phase 2: Parallel Pass 1") + "}\n"
    kernels = kernels.replace("+= 256", "+= THREADS")
    pool = (csrc / "expert_pool.cuh").read_text().replace("#pragma once", "").replace("tiered_moe::expert_pool", "expert_pool")
    pool = "\n".join(line for line in pool.splitlines() if not line.startswith("#include"))
    program = tmp_path / "shared_overlap.cpp"
    program.write_text(PREAMBLE + directory + atoms + pool + WORLD + kernels + DRIVER)
    binary = tmp_path / "shared_overlap"
    table = ",".join("{" + ",".join(map(str, row)) + "}" for row in experts)
    defines = {"LAYERS": len(experts), "WAVE_CAP": wave_cap, "KEEP_ONE_IN": keep_one_in,
               "RATE_BYTES": ",".join(map(str, sizes)), "EXPERTS": table}
    subprocess.run([cxx, "-std=c++20", "-O1", "-pthread", "-w", *(f"-D{k}={v}" for k, v in defines.items()),
                    str(program), "-o", str(binary)], check=True)
    return binary


def _e4m3_bytes(w1_rate: int, w2_rate: int) -> int:
    """Bytes of one DeepSeek V4.1 Flash expert in BVT v4.1 HYB-E4M3, both halves of the two-GPU checkpoint together.

    BVT_V4_ABI.md section 1 stores a 32 x 64 block in 128 * k_step bytes. W1 is [2 * 2304, 5120], W2 is [5120, 2304].
    """
    k_step = {0: 3, 1: 4, 3: 5, 5: 6, 6: 7, 7: 8}
    blocks = (5120 // 32) * (2304 // 64)
    return 128 * blocks * (2 * k_step[w1_rate] + k_step[w2_rate])


# The W1 and W2 rate IDs that voipmonitor/DeepSeek-V4.1-Flash-1214-BVT4.1-HYB-E4M3-2.54bpw-QAD (0f8b94d3) uses, and how
# many of the 384 experts have each pair in layers 0, 14 and 25, from w1_expert_rates and w2_expert_rates in its shards.
E4M3_RATES = ((1, 1), (1, 3), (3, 3), (3, 5), (5, 5), (5, 6), (6, 6))
E4M3_EXPERTS = ((10, 25, 77, 177, 88, 7, 0), (45, 117, 137, 69, 16, 0, 0), (3, 16, 68, 161, 94, 39, 3))


@pytest.mark.parametrize("layers,wave_cap", [(3, 8), (3, 16), (1, 8), (1, 16), (3, 128)])
def test_shared_slots_are_never_read_or_reused_before_their_copy_lands(tmp_path, layers, wave_cap):
    half = 192 if wave_cap == 128 else 16
    binary = _build(tmp_path, wave_cap, (48, 96), ((half, half),) * layers)
    result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout + result.stderr
    if wave_cap == 128:
        # Reject the short ring before submitting any of the wave's copies.
        short = subprocess.run([str(binary), "short"], capture_output=True, text=True, timeout=30)
        assert (short.returncode, short.stdout.strip()) == (3, "trap after 0 copies"), short.stderr


@pytest.mark.parametrize("wave_cap,keep_one_in", [(16, 2), (64, 4), (126, 2)])
def test_slots_are_shared_within_each_e4m3_size(tmp_path, wave_cap, keep_one_in):
    """Run both decode paths with E4M3's seven sizes. Keeping one in four leaves the rarest size without a slot of its own."""
    sizes = tuple(_e4m3_bytes(*rates) for rates in E4M3_RATES)
    assert list(sizes) == sorted(set(sizes)) and all(size % 4096 == 0 for size in sizes)
    result = subprocess.run(
        [str(_build(tmp_path, wave_cap, sizes, E4M3_EXPERTS, keep_one_in))], capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout + result.stderr
