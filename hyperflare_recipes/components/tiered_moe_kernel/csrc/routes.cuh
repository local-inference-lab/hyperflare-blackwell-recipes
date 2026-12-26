// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>

namespace trellis {
// One tile per four occurrences of an expert, in route order. A missing
// lane in the tile reuses the first input and suppresses the output store.
struct Tile {
    static constexpr int width = 4;
    int route[4];
};

// The single pass owns its plan. The 384 possible indices fit in signed
// shorts, so eight occupy the same workspace as four staged int32 indices.
struct PassTile {
    static constexpr int width = 8;
    int16_t route[8];
};
static_assert(sizeof(PassTile) == sizeof(Tile));

// Gate and up read a token; down reads its individual route. Each input
// has two adjacent planes. Padded lanes read the leader but never store.
template <bool Down, int K, class T>
#ifdef __CUDACC__
__host__ __device__ __forceinline__
#else
inline
#endif
int input_plane(const T &tile, int lane, int set) {
    int route = tile.route[4 * set + (lane >> 3)];
    if (route < 0)
        route = tile.route[0];
    return 2 * (Down ? route : route / K) + ((lane >> 2) & 1);
}

template <class T>
#ifdef __CUDACC__
__host__ __device__ __forceinline__
#else
inline
#endif
void collect_route(const int *ids, int routes, int experts, int r, T *tiles) {
    if (r >= routes)
        return;
    int expert = ids[r];
    T t;
    for (int j = 0; j < T::width; ++j)
        t.route[j] = -1;
    if (unsigned(expert) < unsigned(experts)) {
        int earlier = 0;
        for (int j = 0; j < r; j++)
            earlier += ids[j] == expert;
        if (earlier % T::width == 0) {
            t.route[0] = r;
            int count = 1;
            for (int j = r + 1; j < routes && count < T::width; j++)
                if (ids[j] == expert)
                    t.route[count++] = j;
        }
    }
    tiles[r] = t;
}

// Each bit names a tile leader, never a second occurrence in that tile.
template <int Capacity> struct TileLists {
    static constexpr int rates = 4;
    static constexpr int classes = 2 * rates;
    unsigned mask[2][classes][(Capacity + 31) / 32];

    // Resident tiles with a second group share the weight decode. Schedule
    // them first within each rate. Pending tiles retain their rate order.
#ifdef __CUDACC__
    __host__ __device__ __forceinline__
#endif
    static int priority(bool late, int rate, const PassTile &tile) {
        return 2 * rate + (!late && tile.route[4] >= 0);
    }

    // Higher priorities first, stable by route within each class. A
    // priority below every valid class gives the length of the list.
#ifdef __CUDACC__
    __host__ __device__ __forceinline__
#endif
    int rank(int list, int key, int route, int words) const {
        int n = 0;
        for (int q = classes - 1; q >= 0; --q) {
            if (q < key) break;
            const int end = q == key ? route / 32 + 1 : words;
            for (int w = 0; w < end; ++w) {
                unsigned bits = mask[list][q][w];
                if (q == key && w == route / 32)
                    bits &= (1u << (route % 32)) - 1;
#ifdef __CUDA_ARCH__
                n += __popc(bits);
#else
                n += __builtin_popcount(bits);
#endif
            }
        }
        return n;
    }
};

}  // namespace trellis
