// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

// Included in namespace trellis after the projection and rotation helpers.
constexpr int MaxRoutes = K * MaxRows;
static_assert(MaxRoutes <= INT16_MAX);
constexpr int UpGroups = I / 128, DownGroups = H / 128;
constexpr int Bands = H / 512;

template <bool Grouped> struct Schedule {
    static constexpr int UpParts = Grouped ? 1 : GateChunks, DownParts = Grouped ? 1 : DownChunks;
    static constexpr int UpJobs = 2 * UpParts * UpGroups, DownJobs = DownParts * DownGroups;
    static constexpr int Jobs = UpJobs + DownJobs, Batch = (Grouped ? 4 : 120) * I / 2304;
    static constexpr int UpBatches = UpJobs / Batch, DownBatches = DownJobs / Batch;
    static_assert(UpJobs % Batch == 0 && DownJobs % Batch == 0 && MaxRows <= 64);

    // Each queue slot names Batch consecutive jobs of a single projection.
    int queue[MaxRoutes * (Jobs / Batch)], head, tail, total;
    int waiting[MaxRoutes], pending, poller;
    int gate_slices[MaxRoutes][UpGroups], hidden[MaxRoutes];
    int output_slices[MaxRows][Bands], target[MaxRows];
};

template <bool Grouped>
__global__ void plan_inputs(const __nv_bfloat16 *source, const u16 *rot, const int *ids,
                            const int64_t *arrivals, const int *rates, int routes, PassTile *tiles,
                            Schedule<Grouped> *s, Planes x, __nv_bfloat16 *out) {
    using S = Schedule<Grouped>;
    const int lane = threadIdx.x;
    if (blockIdx.x + 1 < gridDim.x) {
        __shared__ float tile[512];
        prepare_input(source, rot, x, tile);
        if constexpr (!Grouped) {
            // Grouped passes share an accumulator cleared before the first demand.
            for (int j = 0; j < 4; j++)
                out[blockIdx.x * 512 + lane * 4 + j] = __float2bfloat16(0.f);
        }
        return;
    }
    using Lists = TileLists<MaxRoutes>;
    __shared__ Lists lists;
    const int words = (routes + 31) / 32;
    // A bit per route records every occurrence, including duplicates in
    // the same row. Rank in this expert's mask picks the tile leader.
    // The scratch is private to the CTA that constructs the schedule.
    extern __shared__ unsigned matches[];
    for (int i = lane; i < E * words; i += blockDim.x)
        matches[i] = 0;
    __syncthreads();
    for (int r = lane; r < routes; r += blockDim.x) {
        int e = ids[r];
        if (unsigned(e) < E)
            atomicOr(matches + r / 32 * E + e, 1u << (r % 32));
    }
    __syncthreads();
    __shared__ int keys[MaxRoutes];
    // All lanes of the final warp vote, including padding. Each warp owns
    // one word in every list and rate, including empty buckets.
    for (int r = lane; r / 32 < words; r += blockDim.x) {
        const int expert = r < routes ? ids[r] : -1;
        PassTile tile;
#pragma unroll
        for (int i = 0; i < PassTile::width; ++i)
            tile.route[i] = -1;
        if (unsigned(expert) < E) {
            unsigned below = (1u << (r % 32)) - 1;
            int rank = __popc(matches[r / 32 * E + expert] & below);
            for (int w = 0; w < r / 32; ++w)
                rank += __popc(matches[w * E + expert]);
            if (rank % PassTile::width == 0) {
                int n = 0;
                for (int w = r / 32; w < words && n < PassTile::width; ++w) {
                    unsigned bits = matches[w * E + expert];
                    if (w == r / 32) bits &= ~below;
                    while (bits && n < PassTile::width) {
                        tile.route[n++] = 32 * w + __ffs(bits) - 1;
                        bits &= bits - 1;
                    }
                }
            }
        }
        if (r < routes)
            tiles[r] = tile;
        int bucket = -1;
        if (tile.route[0] >= 0) {
            const int e = expert, rate = rates[e];
            if (unsigned(rate) >= Lists::rates)
                __trap();
            const bool late = arrivals[e * tiered_moe::arrivals::stride] != tiered_moe::arrivals::ready;
            bucket = late * Lists::classes + Lists::priority(late, rate, tile);
            s->hidden[r] = 0;
        }
        if (r < routes) keys[r] = bucket;
#pragma unroll
        for (int b = 0; b < 2 * Lists::classes; ++b) {
            const unsigned bits = __ballot_sync(0xffffffffu, bucket == b);
            if ((r & 31) == 0)
                lists.mask[b / Lists::classes][b % Lists::classes][r / 32] = bits;
        }
    }
    for (int j = lane; j < routes * (S::Jobs / S::Batch); j += blockDim.x)
        s->queue[j] = -1;
    __syncthreads();
    for (int r = lane; r < routes; r += blockDim.x) {
        const int key = keys[r];
        if (key < 0)
            continue;
        const bool late = key >= Lists::classes;
        const int slot = lists.rank(late, key % Lists::classes, r, words);
        if (late)
            s->waiting[slot] = r;
        else
            for (int j = 0; j < S::UpBatches; ++j)
                s->queue[slot * S::UpBatches + j] = r * S::Jobs + j * S::Batch;
    }
    for (int index = lane; index < routes * UpGroups; index += blockDim.x)
        s->gate_slices[index / UpGroups][index % UpGroups] = 0;
    for (int index = lane; index < routes / K * Bands; index += blockDim.x)
        s->output_slices[index / Bands][index % Bands] = 0;
    if (lane < routes / K) {
        int count = 0;
        for (int j = 0; j < K; j++)
            count += unsigned(ids[lane * K + j]) < E;
        s->target[lane] = count * 4 * S::DownParts;
    }
    __syncthreads();
    if (lane == 0) {
        const int resident = lists.rank(0, -1, 0, words) * S::UpBatches;
        const int pending = lists.rank(1, -1, 0, words);
        s->head = s->poller = 0;
        s->tail = resident;
        s->pending = pending;
        s->total = (resident / S::UpBatches + pending) * S::Jobs;
    }
}

// Chain the releases from all writers of a reduction group.
FI int increment(int *p) {
    int before;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(before) : "l"(p) : "memory");
    return before;
}
FI void publish(int *p, int value) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(value) : "memory");
}
FI bool take_poll_token(int *p) {
    int before;
    asm volatile("atom.acquire.gpu.global.cas.b32 %0, [%1], 0, 1;" : "=r"(before) : "l"(p) : "memory");
    return before == 0;
}
template <bool Down, bool Grouped> FI void enqueue(Schedule<Grouped> *s, int r) {
    using S = Schedule<Grouped>;
    constexpr int count = Down ? S::DownBatches : S::UpBatches;
    int slot = atomicAdd(&s->tail, count);
    for (int j = 0; j < count; ++j)
        publish(s->queue + slot + j, r * S::Jobs + (Down ? S::UpJobs : 0) + j * S::Batch);
}

struct Job {
    int index, ticket;
    bool down;
};

// Claim tickets in order. A blocked ticket depends only on external DMA
// or on jobs already claimed by running CTAs, never on an unlaunched CTA.
template <bool Grouped, bool Split>
FI void reserve(const int *ids, const int64_t *arrivals, Schedule<Grouped> *s, Job *job) {
    using S = Schedule<Grouped>;
    constexpr unsigned all = 0xffffffffu;
    const int lane = threadIdx.x;
    int ticket = 0;
    if (lane == 0)
        ticket = atomicAdd(&s->head, 1);
    ticket = __shfl_sync(all, ticket, 0);
    if (ticket >= s->total) {
        if (lane == 0)
            *job = {-1, 0, false};
        return;
    }
    uint32_t poll_spins = 0;
    for (;;) {
        int base = -1;
        if (lane == 0)
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                         : "=r"(base) : "l"(s->queue + ticket / S::Batch) : "memory");
        if (__shfl_sync(all, base, 0) >= 0) {
            if (lane == 0) {
                int t = base % S::Jobs + ticket % S::Batch;
                *job = {base / S::Jobs, t < S::UpJobs ? t : t - S::UpJobs, t >= S::UpJobs};
            }
            return;
        }
        if (s->pending) {
            int owner = 0;
            if (lane == 0)
                owner = take_poll_token(&s->poller);
            if (__shfl_sync(all, owner, 0)) {
                __syncwarp();
                const bool check_worker = (++poll_spins & 0x3ffffu) == 0u;
                for (int i = lane; i < s->pending; i += 32) {
                    int r = s->waiting[i];
                    if (r < 0)
                        continue;
                    int state = tiered_moe::arrival<Split>(arrivals, ids[r], check_worker, true);
                    if (state < 0)
                        __trap();
                    if (state > 0) {
                        s->waiting[i] = -1;
                        enqueue<false>(s, r);
                    }
                }
                __syncwarp();
                if (lane == 0)
                    publish(&s->poller, 0);
            }
        }
        __nanosleep(256);
    }
}

// The SM120 launch uses the full five-block register budget. No CTA waits
// for an unassigned task or for a block in the directory wait kernel.
template <bool Grouped, bool Split>
__global__ void __launch_bounds__(128, 5)
single_pass(const int *ids, const float *weights, const u32 *pool, const int64_t *w13,
            const int64_t *w2, const int *rates, const uint8_t *up_scales, const uint8_t *down_scales,
            const u16 *rot, const int64_t *pool_bytes, int64_t pool_words, int64_t up_bytes,
            int64_t down_bytes, const int64_t *arrivals, int routes, const PassTile *tiles, Schedule<Grouped> *s,
            Planes x, Planes mid, float *up, float *down, __nv_bfloat16 *out, const int *groups) {
    using S = Schedule<Grouped>;
    __shared__ u32 scratch[4][32][4];
    __shared__ float tile[512];
    __shared__ Job job;
    __shared__ uint64_t last;
    for (;;) {
        if (threadIdx.x < 32)
            reserve<Grouped, Split>(ids, arrivals, s, &job);
        __syncthreads();
        int r = job.index, t = job.ticket;
        if (r < 0)
            return;
        if (!job.down) {
            int group = t % UpGroups;
            project_tile<false, true, Grouped>(x, ids, tiles, rates, w13, pool, up_scales,
                                      up, pool_words, up_bytes, pool_bytes,
                                      r, routes, group, t / UpGroups, scratch);
            __syncthreads();
            if (threadIdx.x == 0)
                last = increment(&s->gate_slices[r][group]) == 2 * S::UpParts - 1;
            __syncthreads();
            if (last) {
                for (int j = threadIdx.x >> 5; j < PassTile::width; j += 4) {
                    int route = tiles[r].route[j];
                    if (route >= 0)
                        activate_group<Grouped>(up, ids, rot, mid, route, group);
                }
                __syncthreads();
                if (threadIdx.x == 0 && increment(s->hidden + r) == UpGroups - 1) {
                    // Both copies are already submitted. Only the last producer
                    // needs to acquire the down weights before publishing jobs.
                    namespace a = tiered_moe::arrivals;
                    if (Split && arrivals[ids[r] * a::stride + a::state] == a::split_device) {
                        uint32_t spins = 0;
                        for (;;) {
                            int state = tiered_moe::arrival<true>(arrivals, ids[r], (++spins & 0x3ffffu) == 0);
                            if (state < 0)
                                __trap();
                            if (state > 0)
                                break;
                            __nanosleep(128);
                        }
                    }
                    enqueue<true>(s, r);
                }
            }
        } else {
            int group = t % DownGroups;
            project_tile<true, true, Grouped>(mid, ids, tiles, rates, w2, pool, down_scales,
                                     down, pool_words, down_bytes, pool_bytes,
                                     r, routes, group, t / DownGroups, scratch);
            __syncthreads();
            const int band = group / 4;
            if (threadIdx.x == 0) {
                uint64_t mask = 0;
                for (int j = 0; j < PassTile::width; j++) {
                    int route = tiles[r].route[j];
                    if (route < 0)
                        break;
                    int row = route / K;
                    if (increment(&s->output_slices[row][band]) == s->target[row] - 1)
                        mask |= 1ULL << row;
                }
                last = mask;
            }
            __syncthreads();
            for (uint64_t mask = last; mask; mask &= mask - 1) {
                int row = __ffsll(mask) - 1;
                if constexpr (Grouped) {
                    unsigned masks[3] = {};
                    cfor<K>([&]<int j>() {
                        int e = ids[row * K + j];
                        if (unsigned(e) < E) {
                            int g = groups[e];
                            masks[g == 0 ? 0 : 2 - (g & 1)] |= 1u << j;
                        }
                    });
                    for (unsigned routes_in_group : masks) {
                        if (routes_in_group) {
                            merge_group<true>(ids, weights, down, rot, nullptr, nullptr, out, row,
                                              band, tile, routes_in_group);
                            __syncthreads();
                        }
                    }
                } else {
                    merge_group(ids, weights, down, rot, nullptr, nullptr, out, row, band, tile);
                    __syncthreads();
                }
            }
        }
        __syncthreads();
    }
}
