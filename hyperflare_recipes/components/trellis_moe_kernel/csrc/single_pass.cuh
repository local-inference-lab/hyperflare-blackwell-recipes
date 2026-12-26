// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

// Included in namespace trellis after the projection and rotation helpers.

constexpr int MaxRoutes = K * MaxRows;
static_assert(MaxRoutes <= INT16_MAX);
constexpr int UpGroups = I / 128, DownGroups = H / 128;
constexpr int Bands = H / 512;
static_assert(UpGroups == 3 * DownChunks);

template <bool Grouped> struct Schedule;

template <> struct Schedule<true> {
    static constexpr int UpParts = 1, DownParts = 1;
    static constexpr int UpJobs = 2 * UpParts * UpGroups, DownJobs = DownParts * DownGroups;
    static constexpr int Jobs = UpJobs + DownJobs, Batch = 4 * I / 2304;
    static constexpr int UpBatches = UpJobs / Batch, DownBatches = DownJobs / Batch;
    static_assert(UpJobs % Batch == 0 && DownJobs % Batch == 0 && MaxRows <= 64);

    int queue[MaxRoutes * (Jobs / Batch)], total;
    int pad_q_[31];
    int head;
    int pad_head_[31];
    int tail;
    int pad_tail_[31];
    int poller, remaining, poll_count, pending;
    int pad_poller_[28];
    int waiting[MaxRoutes];
    int gate_slices[MaxRoutes][UpGroups], hidden[MaxRoutes];
    int output_slices[MaxRows][Bands], target[MaxRows];
};

template <> struct Schedule<false> {
    static constexpr int UpParts = GateChunks, DownParts = DownChunks;
    static constexpr int Batch = 2 * UpParts;
    static constexpr int UpJobs = 2 * UpParts * UpGroups;
    static constexpr int DownJobs = DownParts * DownGroups;
    static constexpr int Jobs = UpJobs + DownJobs;
    static constexpr int UpBatches = UpJobs / Batch, DownBatches = DownJobs / Batch;
    static constexpr int DownBatchesPerDc = DownGroups / Batch;
    static_assert(UpJobs % Batch == 0 && DownJobs % Batch == 0 && DownGroups % Batch == 0 && MaxRows <= 64);

    int queue[MaxRoutes * (Jobs / Batch)], total;
    int pad_q_[31];
    int head;
    int pad_head_[31];
    int tail;
    int pad_tail_[31];
    int poller, remaining, poll_count, pending;
    int pad_poller_[28];
    int waiting[MaxRoutes];
    int gate_slices[MaxRoutes][UpGroups];
    int hidden_chunk[MaxRoutes][DownChunks];
    u32 down_state[MaxRoutes];
    int output_slices[MaxRows][Bands], target[MaxRows];
};

template <bool Grouped, int TileW = PassTile::width>
__global__ void plan_inputs(const __nv_bfloat16 *source, const u16 *rot, const int *ids,
                            const int64_t *arrivals, const int *rates, int routes, PassTile *tiles,
                            Schedule<Grouped> *s, Planes x, __nv_bfloat16 *out) {
    using S = Schedule<Grouped>;
    using Lists = TileLists<MaxRoutes>;
    union Smem {
        float tile[512];
        struct {
            Lists lists;
            int keys[MaxRoutes];
        } sched;
    };
    __shared__ Smem smem;
    const int lane = threadIdx.x;
    if (blockIdx.x + 1 < gridDim.x) {
        prepare_input(source, rot, x, smem.tile);
        if constexpr (!Grouped) {
            for (int j = 0; j < 4; j++)
                out[blockIdx.x * 512 + lane * 4 + j] = __float2bfloat16(0.f);
        }
        return;
    }
    Lists &lists = smem.sched.lists;
    int *keys = smem.sched.keys;
    const int words = (routes + 31) / 32;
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
            if (rank % TileW == 0) {
                int n = 0;
                for (int w = r / 32; w < words && n < TileW; ++w) {
                    unsigned bits = matches[w * E + expert];
                    if (w == r / 32)
                        bits &= ~below;
                    while (bits && n < TileW) {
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
            if constexpr (Grouped) {
                s->hidden[r] = 0;
            } else {
                s->down_state[r] = 0;
                cfor<DownChunks>([&]<int dc>() { s->hidden_chunk[r][dc] = 0; });
            }
        }
        if (r < routes)
            keys[r] = bucket;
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
        s->head = s->poller = s->poll_count = 0;
        s->tail = resident;
        s->pending = s->remaining = pending;
        s->total = (resident / S::UpBatches + pending) * S::Jobs;
    }
}

// Release each writer's partial stores; only the final CTA acquires all writers.
FI bool completes_by(int *p, int delta, int target) {
    int before;
    asm volatile("atom.release.gpu.global.add.u32 %0, [%1], %2;" : "=r"(before) : "l"(p), "r"(delta) : "memory");
    if (before + delta != target)
        return false;
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    return true;
}
FI bool completes(int *p, int target) { return completes_by(p, 1, target); }
FI u32 atomic_or_acq_rel(u32 *p, u32 bits) {
    u32 before;
    asm volatile("atom.acq_rel.gpu.global.or.b32 %0, [%1], %2;" : "=r"(before) : "l"(p), "r"(bits) : "memory");
    return before;
}
FI void publish(int *p, int value) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(value) : "memory");
}
FI int load_acquire_i32(const int *p) {
    int v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
FI int load_relaxed_i32(const int *p) {
    int v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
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
FI void enqueue_down_dc(Schedule<false> *s, int r, int dc) {
    using S = Schedule<false>;
    int slot = atomicAdd(&s->tail, S::DownBatchesPerDc);
    cfor<S::DownBatchesPerDc>([&]<int b>() {
        publish(s->queue + slot + b, r * S::Jobs + S::UpJobs + (S::DownBatchesPerDc * dc + b) * S::Batch);
    });
}

// Release each down chunk dc as soon as its three gate/up groups finish
// activation (and down weights are ready for split_device experts).
template <bool Split>
FI void release_down_after_up_group(const int *ids, const int64_t *arrivals, Schedule<false> *s, int r,
                                    int group) {
    namespace a = tiered_moe::arrivals;
    const int dc = group / 3;
    if (!completes(&s->hidden_chunk[r][dc], 3))
        return;
    const int e = ids[r];
    const bool is_split = Split && arrivals[e * a::stride + a::state] == a::split_device;
    u32 add = 1u << dc;
    if (!is_split) {
        add |= 1u << 16;
    } else {
        const int st = tiered_moe::arrival<true>(arrivals, e, false, false);
        if (st < 0)
            __trap();
        if (st > 0)
            add |= 1u << 16;
    }
    constexpr u32 all_chunks = (1u << DownChunks) - 1u;
    const u32 old = atomic_or_acq_rel(&s->down_state[r], add);
    const u32 now = old | add;
    if (now & (1u << 16)) {
        if (!(old & (1u << 16))) {
            if ((now & all_chunks) == all_chunks) {
                enqueue<true>(s, r);
            } else {
                cfor<DownChunks>([&]<int d>() {
                    if (now & (1u << d))
                        enqueue_down_dc(s, r, d);
                });
            }
        } else {
            enqueue_down_dc(s, r, dc);
        }
    } else if (now == all_chunks) {
        uint32_t spins = 0;
        for (;;) {
            const int st = tiered_moe::arrival<true>(arrivals, e, (++spins & 0x3ffffu) == 0, false);
            if (st < 0)
                __trap();
            if (st > 0)
                break;
            __nanosleep(128);
        }
        atomic_or_acq_rel(&s->down_state[r], 1u << 16);
        enqueue<true>(s, r);
    }
}

struct Job {
    int index, group, chunk;
    bool down;
};

template <bool Grouped> FI Job decode_job(int ticket, int base) {
    using S = Schedule<Grouped>;
    const int r = base / S::Jobs;
    const int off = base - r * S::Jobs;
    const int u = ticket % S::Batch;
    if constexpr (Grouped) {
        const int t = off + u;
        const bool down = (t >= S::UpJobs);
        const int lt = down ? (t - S::UpJobs) : t;
        const int groups = down ? DownGroups : UpGroups;
        return Job{r, lt % groups, lt / groups, down};
    } else {
        if (off < S::UpJobs) {
            return Job{r, off / S::Batch, u, false};
        } else {
            const int d_batch = (off - S::UpJobs) / S::Batch;
            const int dc = d_batch / S::DownBatchesPerDc;
            const int b = d_batch % S::DownBatchesPerDc;
            return Job{r, b * S::Batch + u, dc, true};
        }
    }
}

template <bool Grouped, bool Split>
FI int poll_waiting_locked(const int *ids, const int64_t *arrivals, Schedule<Grouped> *s, int lane) {
    constexpr unsigned all = 0xffffffffu;
    int check_i = 0;
    if (lane == 0) {
        s->poll_count = (s->poll_count + 1) & 0x3ffff;
        check_i = s->poll_count == 0;
    }
    const bool check_worker = __shfl_sync(all, check_i, 0) != 0;
    int added = 0;
    const int pending = s->pending;
    for (int i = lane; i < pending; i += 32) {
        int r = s->waiting[i];
        if (r < 0)
            continue;
        int state = tiered_moe::arrival<Split>(arrivals, ids[r], check_worker, true);
        if (state < 0)
            __trap();
        if (state > 0) {
            s->waiting[i] = -1;
            enqueue<false>(s, r);
            ++added;
        }
    }
    cfor<5>([&]<int bit>() { added += __shfl_down_sync(all, added, 16 >> bit); });
    if (lane == 0 && added > 0)
        publish(&s->remaining, s->remaining - added);
    return __shfl_sync(all, added, 0);
}

// The last arrival can change remaining while a waiter is polling.
// All lanes must reach the same full-warp shuffle, even when it becomes zero.
template <bool Grouped>
FI bool try_poll(Schedule<Grouped> *s, int lane) {
    int owner = 0;
    if (lane == 0 && load_relaxed_i32(&s->remaining) > 0 && load_relaxed_i32(&s->poller) == 0)
        owner = take_poll_token(&s->poller);
    return __shfl_sync(0xffffffffu, owner, 0) != 0;
}

template <bool Grouped, bool Split>
FI void reserve(const int *ids, const int64_t *arrivals, Schedule<Grouped> *s, Job *job,
                int &cached_slot, int &cached_base) {
    using S = Schedule<Grouped>;
    constexpr unsigned all = 0xffffffffu;
    const int lane = threadIdx.x;
    int ticket = 0;
    // Claim every ticket in order, including the first. A CTA waiting for
    // an unpublished slot must never depend on an unlaunched producer.
    if (lane == 0)
        ticket = atomicAdd(&s->head, 1);
    ticket = __shfl_sync(all, ticket, 0);
    if (ticket >= s->total) {
        if (lane == 0)
            *job = {-1, 0, 0, false};
        return;
    }
    // Proactively enqueue late experts whose DMA already landed before single_pass
    // entered. Using ticket == 0 guarantees progress on arbitrary partial grids.
    if (ticket == 0 && try_poll(s, lane)) {
        __syncwarp();
        poll_waiting_locked<Grouped, Split>(ids, arrivals, s, lane);
        __syncwarp();
        if (lane == 0)
            publish(&s->poller, 0);
    }
    const int slot = ticket / S::Batch;
    if (slot == cached_slot) {
        if (lane == 0)
            *job = decode_job<Grouped>(ticket, cached_base);
        return;
    }
    uint32_t sleep_ns = 64;
    for (;;) {
        int base = -1;
        if (lane == 0)
            base = load_acquire_i32(s->queue + slot);
        base = __shfl_sync(all, base, 0);
        if (base >= 0) {
            cached_slot = slot;
            cached_base = base;
            if (lane == 0)
                *job = decode_job<Grouped>(ticket, base);
            return;
        }
        if (try_poll(s, lane)) {
            __syncwarp();
            for (int burst = 0; burst < 8; ++burst) {
                const int added = poll_waiting_locked<Grouped, Split>(ids, arrivals, s, lane);
                if (added > 0)
                    break;
                int ready = 0;
                if (lane == 0)
                    ready = load_acquire_i32(s->queue + slot) >= 0;
                if (__shfl_sync(all, ready, 0))
                    break;
                if (burst + 1 < 8)
                    __nanosleep(256);
            }
            __syncwarp();
            if (lane == 0)
                publish(&s->poller, 0);
            sleep_ns = 64;
            continue;
        }
        __nanosleep(sleep_ns);
        if (sleep_ns < 512)
            sleep_ns <<= 1;
    }
}

template <bool Grouped, bool Split, int MaxSets = 2, int Bps = 5>
__global__ void __launch_bounds__(128, Bps)
single_pass(const int *ids, const float *weights, const u32 *pool, const int64_t *w13,
            const int64_t *w2, const int *rates, const uint8_t *up_scales, const uint8_t *down_scales,
            const u16 *rot, const int64_t *pool_bytes, int64_t pool_words, int64_t up_bytes,
            int64_t down_bytes, const int64_t *arrivals, int routes, const PassTile *tiles,
            Schedule<Grouped> *s, Planes x, Planes mid, float *up, float *down, __nv_bfloat16 *out,
            const int *groups) {
    using S = Schedule<Grouped>;
    union alignas(16) WorkSmem {
        u32 scratch[4][32][4];
        float tile[512];
    };
    __shared__ WorkSmem smem;
    __shared__ Job job;
    __shared__ uint64_t last;

    int cached_slot = -1, cached_base = -1;
    if (threadIdx.x < 32)
        reserve<Grouped, Split>(ids, arrivals, s, &job, cached_slot, cached_base);
    __syncthreads();

    for (;;) {
        const int r = job.index, group = job.group, chunk = job.chunk;
        const bool is_down = job.down;
        if (r < 0)
            return;

        if (!is_down) {
            project_tile<false, true, Grouped, MaxSets>(x, ids, tiles, rates, w13, pool, up_scales, up,
                                                        pool_words, up_bytes, pool_bytes, r, routes, group,
                                                        chunk, smem.scratch);
            __syncthreads();
            int fin = 0;
            if (threadIdx.x == 0) {
                fin = completes(&s->gate_slices[r][group], 2 * S::UpParts);
                last = static_cast<uint64_t>(fin);
            }
            if (threadIdx.x < 32) {
                if (!__shfl_sync(0xffffffffu, fin, 0))
                    reserve<Grouped, Split>(ids, arrivals, s, &job, cached_slot, cached_base);
            }
            __syncthreads();
            if (last) {
                for (int j = threadIdx.x >> 5; j < PassTile::width; j += 4) {
                    int route = tiles[r].route[j];
                    if (route >= 0)
                        activate_group<Grouped>(up, ids, rot, mid, route, group);
                }
                __syncthreads();
                if (threadIdx.x == 0) {
                    if constexpr (!Grouped) {
                        release_down_after_up_group<Split>(ids, arrivals, s, r, group);
                    } else {
                        if (completes(s->hidden + r, UpGroups)) {
                            namespace a = tiered_moe::arrivals;
                            if (Split && arrivals[ids[r] * a::stride + a::state] == a::split_device) {
                                uint32_t spins = 0;
                                for (;;) {
                                    int state =
                                        tiered_moe::arrival<true>(arrivals, ids[r], (++spins & 0x3ffffu) == 0);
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
                }
                if (threadIdx.x < 32) {
                    __syncwarp();
                    reserve<Grouped, Split>(ids, arrivals, s, &job, cached_slot, cached_base);
                }
                __syncthreads();
            }
        } else {
            project_tile<true, true, Grouped, MaxSets>(mid, ids, tiles, rates, w2, pool, down_scales, down,
                                                       pool_words, down_bytes, pool_bytes, r, routes, group,
                                                       chunk, smem.scratch);
            __syncthreads();
            const int band = group / 4;
            int has_fin = 0;
            if (threadIdx.x == 0) {
                uint64_t mask = 0;
                const PassTile &pt = tiles[r];
                for (int j = 0; j < PassTile::width;) {
                    int route = pt.route[j];
                    if (route < 0)
                        break;
                    int row = route / K;
                    int cnt = 1;
                    while (j + cnt < PassTile::width && pt.route[j + cnt] >= 0 &&
                           pt.route[j + cnt] / K == row)
                        ++cnt;
                    if (completes_by(&s->output_slices[row][band], cnt, s->target[row]))
                        mask |= 1ULL << row;
                    j += cnt;
                }
                last = mask;
                has_fin = (mask != 0);
            }
            if (threadIdx.x < 32) {
                if (!__shfl_sync(0xffffffffu, has_fin, 0))
                    reserve<Grouped, Split>(ids, arrivals, s, &job, cached_slot, cached_base);
            }
            __syncthreads();
            if (last) {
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
                                merge_group<true>(ids, weights, down, rot, nullptr, nullptr, out, row, band,
                                                  smem.tile, routes_in_group);
                                __syncthreads();
                            }
                        }
                    } else {
                        merge_group(ids, weights, down, rot, nullptr, nullptr, out, row, band, smem.tile);
                        __syncthreads();
                    }
                }
                if (threadIdx.x < 32)
                    reserve<Grouped, Split>(ids, arrivals, s, &job, cached_slot, cached_base);
                __syncthreads();
            }
        }
    }
}
