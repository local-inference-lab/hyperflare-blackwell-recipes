// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// SM120 Q8_0 dense decode GEMV with a deep programmatic-dependent-launch prologue.
//
// The kernel consumes b12x's resident Q8_0 storage directly: one INT8 block of 32
// values per (column, inner block) plus one FP16 block base, packed as
// `[N/T][K/32][T][32]` values with `T = 128` for a 128-aligned width and `T = 8`
// otherwise, and `[K/32][N]` bases. A launch without an inner-dimension split owns
// complete output columns of one projection, reduces the whole inner dimension
// inside the CTA, and writes the BF16 result.
//
// In-kernel inner-dimension split
// ------------------------------
// A projection narrower than the device's CTA capacity (the dense group's 1024- to
// 8600-column rows) launches 128 to 1075 CTAs, which is one to thirteen waves at
// eight columns per CTA: the read is latency-bound, not bandwidth-bound, and it
// delivers 121 to 519 GB/s of the 773 GB/s the card reaches on a streaming read.
// Splitting the inner dimension (`splits > 1`) multiplies the CTA count of exactly
// those rows without widening a CTA, so every split reads one contiguous block
// range of its columns at full width.
//
// A split-K launch stays one launch: the splits of a column tile publish their
// partial sums in an FP32 scratch plane, and the CTA that arrives last for that tile
// sums the splits in ascending order and writes the BF16 rows. The reduction lives
// in the same kernel, so no reduction launch and no partial-output dependency
// exists. Which CTA arrives last is the only thing the arrival counter decides: the
// sum runs over the splits in index order, so the product is bit-identical to a
// fresh replay. The counter of a tile is monotonic — it is never reset — so the
// arrival count of a launch is `splits` whatever the previous launches did.
//
// Deep programmatic dependent launch
// --------------------------------
// A decode step is a serial chain of small kernels, so the only place a Q8_0
// projection can win wall clock is the window before its producer has published
// the activation row. The Q8_0 payload and its block bases of this launch are
// immutable inputs, so this kernel:
//
//   1. enumerates the exact byte ranges of its own column slice (the value tile
//      of every covered 128- or 8-column group plus the block bases of every
//      inner block) and issues `cp.async.bulk.prefetch.L2.global` for them,
//   2. loads the first Q8_0 cell and its base of every thread into registers,
//   3. only then resolves the stream dependency with `griddepcontrol.wait`,
//   4. reduces with BF16 activations read after the wait, and
//   5. after its stores are visible, fires `griddepcontrol.launch_dependents`
//      so the next kernel of the chain may already start.
//
// Steps 1 and 2 are pure prefetch: they read no value the producer writes, so
// they cannot change a result, and skipping them (`prologue=0`) is a legal
// configuration that isolates their contribution.
//
// Launching with `pdl=1` sets CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
// on the launch, which is the dependent side of PDL; the producer side is the
// `griddepcontrol.launch_dependents` of the kernel before it in the stream.

#include <cstdint>
#include <vector>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

namespace q8cute {
namespace {

// One Q8_0 block: 32 INT8 values and one FP16 block base.
constexpr int kBlockWeights = 32;
// A 128-column value tile is the aligned storage geometry; 8 columns is the
// unaligned one, and `q8_value_block` in the Python side picks the same split.
constexpr int kAlignedColumns = 128;
constexpr int kUnalignedColumns = 8;
// Prefetch granularity of one `cp.async.bulk.prefetch.L2.global` instruction.
constexpr int kPrefetchChunk = 4096;

__device__ __forceinline__ void gdc_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }

__device__ __forceinline__ void gdc_launch_dependents() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

__device__ __forceinline__ void prefetch_l2(const void* address, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(address), "r"(bytes) : "memory");
}

// Sign-extend 16 INT8 values held in `words` into `out`.
__device__ __forceinline__ void s8x16(const int4& words, float (&out)[16]) {
  const int32_t packed[4] = {words.x, words.y, words.z, words.w};
#pragma unroll
  for (int word = 0; word < 4; ++word) {
#pragma unroll
    for (int byte = 0; byte < 4; ++byte) {
      const int32_t value = static_cast<int32_t>(static_cast<uint32_t>(packed[word]) << (24 - 8 * byte)) >> 24;
      out[4 * word + byte] = static_cast<float>(value);
    }
  }
}

// Expand eight BF16 values held in `words` into `out`.
__device__ __forceinline__ void bf16x8(const int4& words, float (&out)[8]) {
  const uint32_t packed[4] = {static_cast<uint32_t>(words.x), static_cast<uint32_t>(words.y),
                              static_cast<uint32_t>(words.z), static_cast<uint32_t>(words.w)};
#pragma unroll
  for (int word = 0; word < 4; ++word) {
    __nv_bfloat162 pair = *reinterpret_cast<const __nv_bfloat162*>(&packed[word]);
    const float2 values = __bfloat1622float2(pair);
    out[2 * word] = values.x;
    out[2 * word + 1] = values.y;
  }
}

// One Q8_0 cell: 32 INT8 weight values, its FP16 block base, and the 32 matching
// activation values of every decoded row.
struct Cell {
  int4 values[2];
  __half base;
};

__device__ __forceinline__ Cell load_cell(const int8_t* address, const __half* base) {
  Cell cell;
  cell.values[0] = *reinterpret_cast<const int4*>(address);
  cell.values[1] = *reinterpret_cast<const int4*>(address + 16);
  cell.base = *base;
  return cell;
}

// Accumulate one whole cell into `acc`: `acc[r] += base * sum_v w[v] * x[r][v]`.
template <int ROWS>
__device__ __forceinline__ void accumulate_cell(const Cell& cell, const __nv_bfloat16* source,
                                                int64_t source_row_stride, int64_t inner_offset,
                                                float (&acc)[ROWS]) {
  float weight[kBlockWeights];
  s8x16(cell.values[0], *reinterpret_cast<float(*)[16]>(weight));
  s8x16(cell.values[1], *reinterpret_cast<float(*)[16]>(weight + 16));
  const float base = __half2float(cell.base);
#pragma unroll
  for (int row = 0; row < ROWS; ++row) {
    const int4* row_words = reinterpret_cast<const int4*>(source + row * source_row_stride + inner_offset);
    float activation[kBlockWeights];
    bf16x8(row_words[0], *reinterpret_cast<float(*)[8]>(activation));
    bf16x8(row_words[1], *reinterpret_cast<float(*)[8]>(activation + 8));
    bf16x8(row_words[2], *reinterpret_cast<float(*)[8]>(activation + 16));
    bf16x8(row_words[3], *reinterpret_cast<float(*)[8]>(activation + 24));
    float sum = 0.0f;
#pragma unroll
    for (int value = 0; value < kBlockWeights; ++value) {
      sum = fmaf(weight[value], activation[value], sum);
    }
    acc[row] = fmaf(sum, base, acc[row]);
  }
}

// Stamp slots of one instrumented launch, written by block 0 thread 0 when the
// caller passes a stamp buffer (an instrumented caller does, a prepared forward
// does not). Entry and prewait span the prologue, waited spans the grid wait, and exit
// spans the whole launch, so the split between prologue work and wait is
// measurable without a profiler.
enum {
  kStampEntry = 0,
  kStampPrewait = 1,
  kStampWaited = 2,
  kStampExit = 3,
  kStampWords = 4,
};

// The device-wide nanosecond counter: stamps of different launches are
// comparable, unlike the per-SM clock.
__device__ __forceinline__ unsigned long long global_time() {
  unsigned long long time;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(time));
  return time;
}

// `cp.async` of one 16-byte chunk into shared memory. The staged payload
// prologue uses it to move a CTA's whole immutable Q8_0 slice before the
// dependency wait; the destination is ordinary shared memory, so the staged
// tile is read with the same access shape as the streamed one.
__device__ __forceinline__ void async_copy_16(void* shared, const void* global) {
  const unsigned int address = static_cast<unsigned int>(__cvta_generic_to_shared(shared));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(address), "l"(global) : "memory");
}

__device__ __forceinline__ void async_commit_wait_all() {
  asm volatile("cp.async.commit_group;" ::: "memory");
  asm volatile("cp.async.wait_group 0;" ::: "memory");
}

// Move one CTA's whole immutable Q8_0 slice of `CNT` columns into shared memory:
// the INT8 cells of every inner block of those columns, then their FP16 block
// bases. The Q8_0 payload stores one value tile of `tile_columns` columns per
// block, so a CTA whose column tile is wider than that value tile needs one
// contiguous run per tile it covers: a run never crosses a tile boundary, and its
// destination is the same column offset inside the staged slice. Nothing here
// depends on the producer, so the copy is issued before the dependency wait.
template <int CNT, int THREADS>
__device__ __forceinline__ void stage_cta_slice(const int8_t* values, const __half* bases,
                                                int8_t* staged_values, __half* staged_bases,
                                                int columns, int tile_columns, int blocks,
                                                int64_t block_stride, int64_t group_bytes,
                                                int first_column) {
  int copied = 0;
  while (copied < CNT) {
    const int column = first_column + copied;
    const int64_t column_group = column / tile_columns;
    const int within_group = column - static_cast<int>(column_group) * tile_columns;
    const int run = min(CNT - copied, tile_columns - within_group);
    const int run_chunks_per_block = run * kBlockWeights / 16;
    const int run_chunks = blocks * run_chunks_per_block;
    const int8_t* payload =
        values + column_group * group_bytes + static_cast<int64_t>(within_group) * kBlockWeights;
    for (int chunk = static_cast<int>(threadIdx.x); chunk < run_chunks; chunk += THREADS) {
      const int block = chunk / run_chunks_per_block;
      const int within = chunk - block * run_chunks_per_block;
      async_copy_16(staged_values + static_cast<int64_t>(block) * CNT * kBlockWeights +
                        static_cast<int64_t>(copied) * kBlockWeights + within * 16,
                    payload + static_cast<int64_t>(block) * block_stride + within * 16);
    }
    copied += run;
  }
  const int base_chunks_per_block = CNT * static_cast<int>(sizeof(__half)) / 16;
  const int base_chunks = blocks * base_chunks_per_block;
  for (int chunk = static_cast<int>(threadIdx.x); chunk < base_chunks; chunk += THREADS) {
    const int block = chunk / base_chunks_per_block;
    const int within = chunk - block * base_chunks_per_block;
    async_copy_16(staged_bases + static_cast<int64_t>(block) * CNT + within * 8,
                  bases + static_cast<int64_t>(block) * columns + first_column + within * 8);
  }
  async_commit_wait_all();
  __syncthreads();
}

// Prefetch the immutable Q8_0 payload of `CNT` columns starting at `first_column`
// into L2. `mask` bit 0 selects the first half of the inner blocks, bit 1 the
// second, and bit 2 the block bases, which the whole grid covers once instead of
// every CTA repeating its own slice.
template <int THREADS>
__device__ __forceinline__ void prefetch_cta_payload(const int8_t* values, const __half* bases,
                                                     int mask, int first_column, int cnt,
                                                     int columns, int tile_columns, int blocks,
                                                     int64_t block_stride, int64_t group_bytes) {
  const int64_t own_bytes = static_cast<int64_t>(blocks) * block_stride;
  const int64_t first_group = first_column / tile_columns;
  const int64_t last_group = (first_column + cnt - 1) / tile_columns;
  for (int half = 0; half < 2; ++half) {
    if ((mask & (1 << half)) == 0) continue;
    const int64_t offset = static_cast<int64_t>(half) * (own_bytes / 2);
    const int64_t length = half == 0 ? own_bytes / 2 : own_bytes - own_bytes / 2;
    const int chunks = static_cast<int>((length + kPrefetchChunk - 1) / kPrefetchChunk);
    for (int64_t column_group = first_group; column_group <= last_group; ++column_group) {
      const int8_t* region = values + column_group * group_bytes + offset;
      for (int chunk = static_cast<int>(threadIdx.x); chunk < chunks; chunk += THREADS) {
        const int64_t start = static_cast<int64_t>(chunk) * kPrefetchChunk;
        const int bytes = static_cast<int>(min(static_cast<int64_t>(kPrefetchChunk), length - start)) & ~15;
        if (bytes > 0) prefetch_l2(region + start, static_cast<uint32_t>(bytes));
      }
    }
  }
  if ((mask & 4) != 0) {
    const int64_t base_bytes = static_cast<int64_t>(blocks) * columns * static_cast<int>(sizeof(__half));
    const int64_t chunks = (base_bytes + kPrefetchChunk - 1) / kPrefetchChunk;
    for (int64_t chunk = blockIdx.x; chunk < chunks; chunk += gridDim.x) {
      const int bytes = static_cast<int>(min(static_cast<int64_t>(kPrefetchChunk), base_bytes - chunk * kPrefetchChunk)) & ~15;
      if (bytes > 0) prefetch_l2(reinterpret_cast<const int8_t*>(bases) + chunk * kPrefetchChunk, bytes);
    }
  }
}

// Reduce the inner-block groups of every column into the shared partial sums. The
// groups hold the same column in the same lane of different warps, so the reduction
// runs in a fixed order and stays deterministic; afterwards the slot of group 0
// holds the column sums and every other slot is spent.
template <int ROWS, int CNT, int THREADS>
__device__ __forceinline__ float* reduce_groups(float (&acc)[ROWS], float* partial, int group,
                                                int column_in_cta) {
  constexpr int GROUPS = THREADS / CNT;
  float* slot = partial + static_cast<int64_t>(threadIdx.x) * ROWS;
#pragma unroll
  for (int row = 0; row < ROWS; ++row) slot[row] = acc[row];
  __syncthreads();
#pragma unroll
  for (int span = GROUPS / 2; span > 0; span >>= 1) {
    if (group < span) {
      float* destination = partial + static_cast<int64_t>(group * CNT + column_in_cta) * ROWS;
      const float* contribution = partial + static_cast<int64_t>((group + span) * CNT + column_in_cta) * ROWS;
#pragma unroll
      for (int row = 0; row < ROWS; ++row) destination[row] += contribution[row];
    }
    __syncthreads();
  }
  return partial + static_cast<int64_t>(column_in_cta) * ROWS;
}

// Reduce the groups and store the BF16 rows of the unsplit launch.
template <int ROWS, int CNT, int THREADS>
__device__ __forceinline__ void reduce_and_store(float (&acc)[ROWS], float* partial, int group,
                                                 int column_in_cta, int column, int columns,
                                                 __nv_bfloat16* output) {
  const float* slot = reduce_groups<ROWS, CNT, THREADS>(acc, partial, group, column_in_cta);
  if (group == 0) {
#pragma unroll
    for (int row = 0; row < ROWS; ++row) {
      output[static_cast<int64_t>(row) * columns + column] = __float2bfloat16_rn(slot[row]);
    }
  }
}

// Reduce the groups and store the column sums of one inner-dimension split. `row * CNT
// + column_in_cta` is the position of this column inside the tile's partial plane, so
// the splits of a tile write one plane each and the last arrival reduces them.
template <int ROWS, int CNT, int THREADS>
__device__ __forceinline__ void reduce_to_partials(float (&acc)[ROWS], float* partial, int group,
                                                   int column_in_cta, float* destination) {
  const float* slot = reduce_groups<ROWS, CNT, THREADS>(acc, partial, group, column_in_cta);
  if (group == 0) {
#pragma unroll
    for (int row = 0; row < ROWS; ++row) destination[static_cast<int64_t>(row) * CNT + column_in_cta] = slot[row];
  }
}

// Sum the partial planes of a column tile and store its BF16 rows.
//
// The splits are summed in ascending order, so the product is independent of the
// order in which the splitting CTAs arrived. `first_column` is the first output
// column of the tile.
template <int ROWS, int CNT, int THREADS>
__device__ __forceinline__ void reduce_splits_and_store(const float* partials, int splits, int tile,
                                                        int columns, int first_column,
                                                        __nv_bfloat16* output) {
  constexpr int UNITS = CNT * ROWS;
  for (int unit = static_cast<int>(threadIdx.x); unit < UNITS; unit += THREADS) {
    const int column_in_cta = unit % CNT;
    const int row = unit / CNT;
    float sum = 0.0f;
    for (int split = 0; split < splits; ++split) {
      sum += partials[(static_cast<int64_t>(tile) * splits + split) * UNITS + row * CNT + column_in_cta];
    }
    output[static_cast<int64_t>(row) * columns + first_column + column_in_cta] = __float2bfloat16_rn(sum);
  }
}

// Stream the CTA's column slice, reduce the inner dimension across the CTA, and
// store the BF16 result rows.
//
// Thread geometry: `CNT` columns per CTA, `THREADS / CNT` inner-block groups, so
// thread `t` owns column `t % CNT` and the inner blocks congruent to `t / CNT`
// modulo `THREADS / CNT`. One warp therefore reads `CNT * 32` contiguous payload
// bytes per inner block (1024 B at CNT=32 in a 128-column tile, 256 B at CNT=8 in
// a tile of 8 columns), and the block bases of those columns, which are contiguous
// as well.
//
// Occupancy and signal placement (the v6 pair tuning):
//
//   `grid_cap` above zero launches fewer CTAs than the projection has column
//     tiles and strides the tiles over the launched grid, so a producer can leave
//     SMs free for the prologue of its dependent. It changes no arithmetic: a
//     tile's reduction never spans CTAs.
//   `signal` selects where the CTA publishes `griddepcontrol.launch_dependents`:
//     0 after its stores (the v5 placement), 1 after the last activation read of
//     its last tile (the dependent may start its prologue while this CTA still
//     reduces and stores), and 2 at kernel entry (the dependent may start as soon
//     as the grid is resident). The memory contract is unchanged in all three:
//     the dependent resolves `griddepcontrol.wait`, which is what makes the
//     producer's stores visible, so the placement only moves the launch, never
//     the visibility.
template <int ROWS, int CNT, int THREADS, bool SPLIT>
__global__ __launch_bounds__(THREADS) void q8_gemv_kernel(
    const __nv_bfloat16* __restrict__ source, const int8_t* __restrict__ values,
    const __half* __restrict__ bases, __nv_bfloat16* __restrict__ output, const int columns,
    const int inner, const int tile_columns, const int pdl, const int prologue, const int signal,
    const int splits, float* __restrict__ partials, unsigned int* __restrict__ arrivals,
    unsigned long long* __restrict__ stamps) {
  constexpr int GROUPS = THREADS / CNT;
  static_assert(GROUPS > 0 && (GROUPS & (GROUPS - 1)) == 0, "the inner-block groups must be a power of two");
  const int blocks = inner / kBlockWeights;
  const int tiles = columns / CNT;
  // An unsplit launch maps its block index onto a column tile directly (a capped grid
  // strides several tiles); a split-K launch maps it onto (split, tile), so the grid
  // is `tiles * splits` and every CTA owns exactly one tile.
  const int split = SPLIT ? static_cast<int>(blockIdx.x) / tiles : 0;
  const int first_tile = SPLIT ? static_cast<int>(blockIdx.x) - split * tiles
                               : static_cast<int>(blockIdx.x);
  // The inner blocks this split owns: one contiguous range, so its payload is one run
  // of the column group. The last split is bounded by the inner dimension. An unsplit
  // launch owns every block, which the template folds to a constant.
  const int slice = SPLIT ? (blocks + splits - 1) / splits : blocks;
  const int first_block = SPLIT ? split * slice : 0;
  const int last_block = SPLIT ? min(blocks, first_block + slice) : blocks;
  const int column_in_cta = threadIdx.x % CNT;
  const int group = threadIdx.x / CNT;
  // Bytes between the same column of two neighbouring inner blocks, and the size
  // of one whole column group's payload.
  const int64_t block_stride = static_cast<int64_t>(tile_columns) * kBlockWeights;
  const int64_t group_bytes = static_cast<int64_t>(blocks) * block_stride;
  const bool stamping = stamps != nullptr && blockIdx.x == 0 && threadIdx.x == 0;
  if (stamping) stamps[kStampEntry] = global_time();
  if (signal == 2 && pdl != 0) gdc_launch_dependents();

  extern __shared__ float partial[];
  int8_t* staged_values = reinterpret_cast<int8_t*>(partial + static_cast<int64_t>(THREADS) * ROWS);
  __half* staged_bases = reinterpret_cast<__half*>(staged_values + static_cast<int64_t>(CNT) * inner);
  // The staged prologue owns exactly one column tile, so a capped grid (a
  // producer tuning) keeps the streamed path. The decision has to be uniform over
  // the block: every thread of the CTA copies its share of the slice and the copy
  // wait ends in a `__syncthreads()`, so a thread-dependent condition would put a
  // barrier inside a divergent branch. An inner dimension with fewer blocks than
  // groups leaves the high groups without a block; they still stage, copy, and
  // contribute zero, exactly as they do on the streamed path.
  const bool staged = !SPLIT && (prologue & 32) != 0 && tiles <= static_cast<int>(gridDim.x);
  if (staged) {
    // 1. Move this CTA's whole immutable Q8_0 slice into shared memory: the
    // INT8 cells of its CNT columns for all inner blocks, and the FP16 block
    // bases of those columns. Nothing here depends on the producer, so it runs
    // before the wait and the wait then only covers the activation row.
    stage_cta_slice<CNT, THREADS>(values, bases, staged_values, staged_bases, columns, tile_columns,
                                  blocks, block_stride, group_bytes,
                                  static_cast<int>(blockIdx.x) * CNT);
  } else if (prologue != 0) {
    // 1. Prefetch this CTA's immutable Q8_0 payload into L2. `prologue` selects the
    // range: bit 0 the first half of the inner blocks, bit 1 the second half, bit 2
    // the block bases, bit 3 the register preload of the first cell. Prefetching a
    // block whose demand load follows immediately reads it twice, so the halves are
    // separable and measured independently.
    prefetch_cta_payload<THREADS>(values, bases, prologue, first_tile * CNT, CNT, columns,
                                  tile_columns, blocks, block_stride, group_bytes);
  }

  for (int tile = first_tile; tile < tiles; tile += static_cast<int>(gridDim.x)) {
    const int first_column = tile * CNT;
    const int column = first_column + column_in_cta;
    const int64_t column_group = column / tile_columns;
    const int within_group = column - static_cast<int>(column_group) * tile_columns;
    const int8_t* cell = values + column_group * group_bytes + static_cast<int64_t>(within_group) * kBlockWeights;
    const __half* base = bases + column;
    Cell preloaded;
    Cell preloaded_next;
    if (!staged && prologue != 0) {
      // 2. Take the first cells of every thread for real, so the dependent phase
      // begins with its weight words already in registers. A thread's cells are
      // `GROUPS` inner blocks apart, so two of them cover a quarter to a half of
      // the CTA's payload at no duplicate traffic: these are the words it
      // computes with. A narrow inner dimension has fewer blocks than groups; a
      // group without a block owns no cell and contributes zero to the reduction.
      const int first_cell = first_block + group;
      if ((prologue & 8) != 0 && first_cell < last_block) {
        preloaded = load_cell(cell + static_cast<int64_t>(first_cell) * block_stride,
                              base + static_cast<int64_t>(first_cell) * columns);
      }
      if ((prologue & 16) != 0) {
        const int64_t next = static_cast<int64_t>(first_cell) + GROUPS;
        if (next < last_block) {
          preloaded_next = load_cell(cell + next * block_stride, base + next * columns);
        }
      }
    }

    // 3. Resolve the programmatic dependency: `source` is the only input the
    // producer of this launch writes.
    if (stamping) stamps[kStampPrewait] = global_time();
    if (pdl) gdc_wait();
    if (stamping) stamps[kStampWaited] = global_time();

    float acc[ROWS];
#pragma unroll
    for (int row = 0; row < ROWS; ++row) acc[row] = 0.0f;

    if (staged) {
      // 4. The whole weight slice is already resident, so the dependent phase is
      // the activation row and the reduction only.
      int block = group;
      for (; block < blocks; block += GROUPS) {
        const Cell current = load_cell(
            staged_values + static_cast<int64_t>(block) * CNT * kBlockWeights +
                static_cast<int64_t>(column_in_cta) * kBlockWeights,
            staged_bases + static_cast<int64_t>(block) * CNT + column_in_cta);
        accumulate_cell<ROWS>(current, source, inner, static_cast<int64_t>(block) * kBlockWeights, acc);
      }
    } else {
      int block = first_block + group;
      if ((prologue & 8) != 0 && block < last_block) {
        accumulate_cell<ROWS>(preloaded, source, inner, static_cast<int64_t>(block) * kBlockWeights, acc);
        block += GROUPS;
      }
      if ((prologue & 16) != 0 && block < last_block) {
        accumulate_cell<ROWS>(preloaded_next, source, inner, static_cast<int64_t>(block) * kBlockWeights, acc);
        block += GROUPS;
      }
      for (; block < last_block; block += GROUPS) {
        const Cell current = load_cell(cell + static_cast<int64_t>(block) * block_stride,
                                       base + static_cast<int64_t>(block) * columns);
        accumulate_cell<ROWS>(current, source, inner, static_cast<int64_t>(block) * kBlockWeights, acc);
      }
    }

    // 5. The dependent may start its prologue here: this CTA has read every
    // activation value it needs, and the wait of the dependent still guarantees
    // that these stores are visible.
    if (signal == 1 && pdl != 0 && tile + static_cast<int>(gridDim.x) >= tiles) {
      gdc_launch_dependents();
    }
    if constexpr (!SPLIT) {
      reduce_and_store<ROWS, CNT, THREADS>(acc, partial, group, column_in_cta, column, columns, output);
      __syncthreads();
    } else {
      // The thread that learns it is the last arrival of its column tile sets this, so
      // the whole block takes part in the split reduction.
      __shared__ int last_arrival;
      // 6. Publish this split's column sums and hand the tile to the CTA that arrives
      // last. The arrival counter is monotonic, so a launch adds exactly `splits`
      // arrivals to its tile's counter whatever the launches before it did.
      reduce_to_partials<ROWS, CNT, THREADS>(
          acc, partial, group, column_in_cta,
          partials + (static_cast<int64_t>(tile) * splits + split) * (CNT * ROWS));
      // Every thread publishes its own partial store before the arrival, so the last
      // arrival observes all of them (the threadfence reduction pattern).
      __threadfence();
      __syncthreads();
      if (threadIdx.x == 0) {
        const unsigned int ticket = atomicAdd(arrivals + tile, 1u);
        last_arrival = (ticket % static_cast<unsigned int>(splits)) == static_cast<unsigned int>(splits - 1);
      }
      __syncthreads();
      if (last_arrival) {
        __threadfence();
        reduce_splits_and_store<ROWS, CNT, THREADS>(partials, splits, tile, columns, first_column, output);
        __syncthreads();
        if (threadIdx.x == 0) arrivals[tile] = 0u;
      }
    }
  }

  // 6. The v5 placement: publish the stores, then let the next kernel of the
  // chain start.
  if (signal == 0 && pdl != 0) {
    __threadfence();
    gdc_launch_dependents();
  }
  if (stamping) stamps[kStampExit] = global_time();
}
// Multi-row tensor-core decode GEMV
// --------------------------------
// The scalar kernel above reduces with one FP32 fused multiply-add per weight and
// decoded row, so a round of six rows spends six multiplies and six BF16 expansions
// on every INT8 payload value. That launch is instruction bound: on the 6552-column
// row it takes 38.9 us against 24.5 us for one row, while the payload read alone is
// about 21 us at the device's measured read bandwidth.
//
// The kernel below keeps the weight reuse of the scalar launch, one DRAM read of one
// Q8_0 tile for the whole round, and moves the reduction onto the BF16 tensor core:
// a warp owns eight output columns over an inner range, decodes each 32-value Q8_0
// cell into the BF16 fragments of `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`,
// and accumulates the round's rows in the fragment's FP32 accumulators. Only rows 0
// to 7 are read, so the fragment halves that address rows 8 to 15 stay zero. The
// single rounding step is the BF16 fragment value of `int8_value * block_base`, so
// the test bounds this launch against the float64 product like the scalar launch.
//
// Warps that share a column tile split the inner dimension and sum their fragments
// in ascending range order before the store, which is what gives a narrow projection
// enough warps for the device and keeps the product independent of which warp
// finished last. The launch carries the prologue and the stream geometry of the
// scalar launch: the CTA's payload is prefetched into L2 or staged into shared
// memory before `griddepcontrol.wait`, and the caller places the signal. A warp owns
// complete columns, so no partial-sum plane and no split-K reduction exist: one
// launch writes the BF16 rows.

// The B fragment of one 16-wide inner step: the two INT8 values this lane owns,
// scaled by their block base and rounded to the BF16 pair the tensor-core dot
// consumes.
__device__ __forceinline__ uint32_t b_fragment(const int8_t* cell, int inner_offset, float base) {
  const int32_t packed = *reinterpret_cast<const int16_t*>(cell + inner_offset);
  const float low = static_cast<float>(static_cast<int8_t>(static_cast<uint32_t>(packed) & 0xffu)) * base;
  const float high = static_cast<float>(static_cast<int8_t>((static_cast<uint32_t>(packed) >> 8) & 0xffu)) * base;
  union {
    __nv_bfloat162 pair;
    uint32_t bits;
  } value;
  value.pair = __floats2bfloat162_rn(low, high);
  return value.bits;
}

// The A fragment half of one 16-wide inner step: two BF16 activation values of
// the row this lane owns, at the inner offsets of its fragment quarter.
__device__ __forceinline__ uint32_t a_fragment(const __nv_bfloat16* row, int inner_offset) {
  return *reinterpret_cast<const uint32_t*>(row + inner_offset);
}

// `d += a * b` for one 16x8x16 BF16 tensor-core tile, with the FP32 accumulation
// of the fragment.
__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// One decode round of ROWS rows over CNT columns per CTA, with one warp per
// (column sub-tile, inner range) pair. `SUB` is the number of eight-column
// sub-tiles of the CTA, `KSPLIT` the number of warps that share each sub-tile by
// walking disjoint ranges of the inner dimension, and `WARPS = SUB * KSPLIT` the
// CTA's warp count. Splitting the inner dimension is what gives a narrow
// projection enough warps for the device: eight columns over the whole inner
// dimension is one warp of work, and a projection of 1024 columns is 128 of them.
// The warp that owns the first inner range sums the ranges in ascending order, so
// the product does not depend on which warp arrived last.
//
// Thread geometry: lane `4 * g + q` owns the fragment rows and columns of group
// `g` and the inner pairs `2 * q` and `2 * q + 8` of every 16-wide inner step.
template <int ROWS, int SUB, int WARPS, int KSPLIT>
__global__ __launch_bounds__(32 * WARPS) void q8_gemv_mma_kernel(
    const __nv_bfloat16* __restrict__ source, const int8_t* __restrict__ values,
    const __half* __restrict__ bases, __nv_bfloat16* __restrict__ output, const int columns,
    const int inner, const int tile_columns, const int pdl, const int prologue, const int signal,
    unsigned long long* __restrict__ stamps) {
  static_assert(ROWS >= 1 && ROWS <= 8, "the tensor-core path reads one to eight activation rows");
  static_assert(SUB >= 1 && KSPLIT >= 1 && WARPS == SUB * KSPLIT, "every warp owns one sub-tile range");
  constexpr int THREADS = 32 * WARPS;
  constexpr int CNT = 8 * SUB;
  const int blocks = inner / kBlockWeights;
  const int first_column = static_cast<int>(blockIdx.x) * CNT;
  // Bytes between the same column of two neighbouring inner blocks, and the size of
  // one whole column group's payload.
  const int64_t block_stride = static_cast<int64_t>(tile_columns) * kBlockWeights;
  const int64_t group_bytes = static_cast<int64_t>(blocks) * block_stride;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int fragment_group = lane >> 2;
  const int quad = lane & 3;
  // The sub-tile this warp owns and the inner range it reduces. Warps of one
  // sub-tile are consecutive, so warp `SUB * j + sub` owns range `j` of sub-tile
  // `sub`.
  const int sub = warp / KSPLIT;
  const int split = warp - sub * KSPLIT;
  const int slice = (blocks + KSPLIT - 1) / KSPLIT;
  const int first_block = split * slice;
  const int last_block = min(blocks, first_block + slice);
  const bool stamping = stamps != nullptr && blockIdx.x == 0 && threadIdx.x == 0;
  if (stamping) stamps[kStampEntry] = global_time();
  if (signal == 2 && pdl != 0) gdc_launch_dependents();

  // The staged slice is the payload of this CTA's whole column tile, laid out
  // exactly as the streamed one, so a warp reads it with the same addressing.
  // The dynamic allocation restates the scalar kernel's partial-sum declaration;
  // this kernel spends it on the staged slice only.
  extern __shared__ float dynamic_shared[];
  int8_t* staged_values = reinterpret_cast<int8_t*>(
      (reinterpret_cast<uintptr_t>(dynamic_shared) + 15u) & ~static_cast<uintptr_t>(15u));
  __half* staged_bases =
      reinterpret_cast<__half*>(staged_values + static_cast<int64_t>(CNT) * inner);
  const bool staged_path = (prologue & 32) != 0;
  if (staged_path) {
    stage_cta_slice<CNT, THREADS>(values, bases, staged_values, staged_bases, columns, tile_columns,
                                  blocks, block_stride, group_bytes, first_column);
  } else if (prologue != 0) {
    prefetch_cta_payload<THREADS>(values, bases, prologue, first_column, CNT, columns, tile_columns,
                                  blocks, block_stride, group_bytes);
  }

  // 3. Resolve the programmatic dependency: `source` is the only input the
  // producer of this launch writes.
  if (stamping) stamps[kStampPrewait] = global_time();
  if (pdl) gdc_wait();
  if (stamping) stamps[kStampWaited] = global_time();

  // The inner ranges of one sub-tile publish their FP32 fragments here, and the
  // first range sums them in ascending order before the store.
  __shared__ float fragments[KSPLIT * CNT * ROWS];

  const int column_in_cta = 8 * sub + fragment_group;
  const int column = first_column + column_in_cta;
  const int64_t column_group = column / tile_columns;
  const int within_group = column - static_cast<int>(column_group) * tile_columns;
  const int8_t* streamed_cell =
      values + column_group * group_bytes + static_cast<int64_t>(within_group) * kBlockWeights;
  const __half* streamed_base = bases + column;
  const __nv_bfloat16* activation =
      fragment_group < ROWS ? source + static_cast<int64_t>(fragment_group) * inner : nullptr;
  float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int block = first_block; block < last_block; ++block) {
    int8_t const* cell;
    const __half* base;
    if (staged_path) {
      cell = staged_values + static_cast<int64_t>(block) * CNT * kBlockWeights +
             static_cast<int64_t>(column_in_cta) * kBlockWeights;
      base = staged_bases + static_cast<int64_t>(block) * CNT + column_in_cta;
    } else {
      cell = streamed_cell + static_cast<int64_t>(block) * block_stride;
      base = streamed_base + static_cast<int64_t>(block) * columns;
    }
    const float scale = __half2float(*base);
    // Two 16-wide inner steps cover one 32-value Q8_0 cell. The A fragment
    // halves that address rows 8 to 15 are zero, so only the low halves of the
    // two activation rows this lane owns are read.
    for (int half = 0; half < 2; ++half) {
      const int inner_offset = block * kBlockWeights + half * 16;
      uint32_t a[4] = {0u, 0u, 0u, 0u};
      if (activation != nullptr) {
        a[0] = a_fragment(activation, inner_offset + 2 * quad);
        a[2] = a_fragment(activation, inner_offset + 2 * quad + 8);
      }
      const uint32_t b[2] = {b_fragment(cell, half * 16 + 2 * quad, scale),
                             b_fragment(cell, half * 16 + 2 * quad + 8, scale)};
      mma_bf16(d, a, b);
    }
  }

  if constexpr (KSPLIT == 1) {
    if (fragment_group < ROWS) {
      __nv_bfloat16* destination =
          output + static_cast<int64_t>(fragment_group) * columns + first_column + 8 * sub + 2 * quad;
      destination[0] = __float2bfloat16_rn(d[0]);
      destination[1] = __float2bfloat16_rn(d[1]);
    }
  } else {
    // The lane's output columns of the fragment are `2 * quad` and `2 * quad + 1`
    // of its sub-tile, while the weight column it loads is its fragment group.
    const int output_column_in_cta = 8 * sub + 2 * quad;
    if (fragment_group < ROWS) {
      fragments[(split * CNT + output_column_in_cta) * ROWS + fragment_group] = d[0];
      fragments[(split * CNT + output_column_in_cta + 1) * ROWS + fragment_group] = d[1];
    }
    __syncthreads();
    if (split == 0 && fragment_group < ROWS) {
      float sum[2] = {0.0f, 0.0f};
      for (int range = 0; range < KSPLIT; ++range) {
        sum[0] += fragments[(range * CNT + output_column_in_cta) * ROWS + fragment_group];
        sum[1] += fragments[(range * CNT + output_column_in_cta + 1) * ROWS + fragment_group];
      }
      __nv_bfloat16* destination =
          output + static_cast<int64_t>(fragment_group) * columns + first_column + output_column_in_cta;
      destination[0] = __float2bfloat16_rn(sum[0]);
      destination[1] = __float2bfloat16_rn(sum[1]);
    }
  }

  // The dependent may start its prologue once these stores are visible.
  if (signal != 2 && pdl != 0) {
    __threadfence();
    gdc_launch_dependents();
  }
  if (stamping) stamps[kStampExit] = global_time();
}

struct Geometry {
  int rows;
  int columns;
  int inner;
  int tile_columns;
};

template <int ROWS, int CNT, int THREADS, bool SPLIT>
void launch_geometry(const Geometry& geometry, const void* source, const void* values, const void* bases,
                     void* output, int pdl, int prologue, int signal, int grid_cap, int splits,
                     float* partials, unsigned int* arrivals, unsigned long long* stamps,
                     cudaStream_t stream) {
  const int tiles = geometry.columns / CNT;
  // A split-K launch owns one tile per CTA, so its grid is the tile count times the
  // split count; an unsplit launch may be capped to fewer CTAs than it has tiles.
  const int grid = SPLIT ? tiles * splits : ((grid_cap > 0 && grid_cap < tiles) ? grid_cap : tiles);
  // The staged prologue owns one column tile per CTA, so it only applies to an
  // uncapped launch. `slice` is the shared-memory footprint of that tile.
  const bool staged = !SPLIT && (prologue & 32) != 0 && grid >= tiles;
  const int64_t slice = static_cast<int64_t>(CNT) * geometry.inner +
                        static_cast<int64_t>(CNT) * (geometry.inner / kBlockWeights) *
                            static_cast<int>(sizeof(__half));
  const int smem = static_cast<int>(static_cast<int64_t>(THREADS) * ROWS * static_cast<int>(sizeof(float)) +
                                    (staged ? slice : 0));
  if (staged) {
    // A staged tile is larger than the 48 KB default dynamic limit at most
    // prepared widths, so the function's limit is raised once per device.
    int dev = 0;
    AT_CUDA_CHECK(cudaGetDevice(&dev));
    static int configured_bytes[64] = {};
    if (dev < 0 || dev >= 64 || smem > configured_bytes[dev]) {
      AT_CUDA_CHECK(cudaFuncSetAttribute(q8_gemv_kernel<ROWS, CNT, THREADS, SPLIT>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      if (dev >= 0 && dev < 64) configured_bytes[dev] = smem;
    }
  }
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(grid, 1, 1);
  config.blockDim = dim3(THREADS, 1, 1);
  config.dynamicSmemBytes = smem;
  config.stream = stream;
  cudaLaunchAttribute attributes[1];
  if (pdl != 0) {
    attributes[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attributes[0].val.programmaticStreamSerializationAllowed = 1;
    config.attrs = attributes;
    config.numAttrs = 1;
  }
  auto kernel = &q8_gemv_kernel<ROWS, CNT, THREADS, SPLIT>;
  AT_CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, static_cast<const __nv_bfloat16*>(source),
                                   static_cast<const int8_t*>(values), static_cast<const __half*>(bases),
                                   static_cast<__nv_bfloat16*>(output), geometry.columns, geometry.inner,
                                   geometry.tile_columns, pdl, prologue, signal, splits, partials,
                                   arrivals, stamps));
}
constexpr int kTactics[][2] = {
    {8, 128}, {8, 256}, {8, 512}, {16, 128}, {16, 256}, {16, 512}, {32, 128}, {32, 256}, {32, 512},
};
// The (columns per CTA, threads per CTA) families of the tensor-core multi-row
// launch. A family is one eight-column sub-tile per warp on the inner range that
// warp reduces, so the threads are the warps of all sub-tiles and ranges.
constexpr int kMmaTactics[][2] = {{8, 32}, {8, 128}, {8, 256}, {16, 128}, {16, 256}, {32, 512}};

// Launch one multi-row tensor-core decode GEMV. It owns one column tile per CTA,
// so it has no grid cap and no inner split: a warp reduces complete columns.
template <int ROWS, int SUB, int WARPS, int KSPLIT>
void launch_mma(const Geometry& geometry, const void* source, const void* values, const void* bases,
                void* output, int pdl, int prologue, int signal, unsigned long long* stamps,
                cudaStream_t stream) {
  constexpr int CNT = 8 * SUB;
  constexpr int THREADS = 32 * WARPS;
  const bool staged = (prologue & 32) != 0;
  const int64_t slice = static_cast<int64_t>(CNT) * geometry.inner +
                        static_cast<int64_t>(CNT) * (geometry.inner / kBlockWeights) *
                            static_cast<int>(sizeof(__half));
  // The staged slice starts at the aligned beginning of the dynamic allocation.
  const int smem = staged ? static_cast<int>(slice + 16) : 0;
  if (staged) {
    int dev = 0;
    AT_CUDA_CHECK(cudaGetDevice(&dev));
    static int configured_bytes[64] = {};
    if (dev < 0 || dev >= 64 || smem > configured_bytes[dev]) {
      AT_CUDA_CHECK(cudaFuncSetAttribute(q8_gemv_mma_kernel<ROWS, SUB, WARPS, KSPLIT>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      if (dev >= 0 && dev < 64) configured_bytes[dev] = smem;
    }
  }
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(geometry.columns / CNT, 1, 1);
  config.blockDim = dim3(THREADS, 1, 1);
  config.dynamicSmemBytes = smem;
  config.stream = stream;
  cudaLaunchAttribute attributes[1];
  if (pdl != 0) {
    attributes[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attributes[0].val.programmaticStreamSerializationAllowed = 1;
    config.attrs = attributes;
    config.numAttrs = 1;
  }
  auto kernel = &q8_gemv_mma_kernel<ROWS, SUB, WARPS, KSPLIT>;
  AT_CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, static_cast<const __nv_bfloat16*>(source),
                                   static_cast<const int8_t*>(values), static_cast<const __half*>(bases),
                                   static_cast<__nv_bfloat16*>(output), geometry.columns, geometry.inner,
                                   geometry.tile_columns, pdl, prologue, signal, stamps));
}

void dispatch_rows(int rows, int columns, int inner, int tile_columns, const void* source, const void* values,
                   const void* bases, void* output, int cnt, int threads, int pdl, int prologue,
                   int signal, int grid_cap, int splits, float* partials, unsigned int* arrivals,
                   unsigned long long* stamps, cudaStream_t stream) {
  const Geometry geometry{rows, columns, inner, tile_columns};
#define Q8CUTE_LAUNCH(ROWS, CNT, THREADS, LINK)                                                          \
  if (rows == (ROWS) && cnt == (CNT) && threads == (THREADS)) {                                          \
    LINK(ROWS, CNT, THREADS);                                                                            \
    return;                                                                                              \
  }
#define Q8CUTE_RUN(ROWS, CNT, THREADS)                                                                   \
  if (splits > 1) {                                                                                       \
    launch_geometry<ROWS, CNT, THREADS, true>(geometry, source, values, bases, output, pdl, prologue,     \
                                              signal, grid_cap, splits, partials, arrivals, stamps,       \
                                              stream);                                                    \
  } else {                                                                                                \
    launch_geometry<ROWS, CNT, THREADS, false>(geometry, source, values, bases, output, pdl, prologue,    \
                                               signal, grid_cap, splits, partials, arrivals, stamps,      \
                                               stream);                                                   \
  }
#define Q8CUTE_TACTICS(ROWS)                                                                             \
  Q8CUTE_LAUNCH(ROWS, 8, 128, Q8CUTE_RUN)                                                                \
  Q8CUTE_LAUNCH(ROWS, 8, 256, Q8CUTE_RUN)                                                                \
  Q8CUTE_LAUNCH(ROWS, 8, 512, Q8CUTE_RUN)                                                                \
  Q8CUTE_LAUNCH(ROWS, 16, 128, Q8CUTE_RUN)                                                               \
  Q8CUTE_LAUNCH(ROWS, 16, 256, Q8CUTE_RUN)                                                               \
  Q8CUTE_LAUNCH(ROWS, 16, 512, Q8CUTE_RUN)                                                               \
  Q8CUTE_LAUNCH(ROWS, 32, 128, Q8CUTE_RUN)                                                               \
  Q8CUTE_LAUNCH(ROWS, 32, 256, Q8CUTE_RUN)                                                               \
  Q8CUTE_LAUNCH(ROWS, 32, 512, Q8CUTE_RUN)
  Q8CUTE_TACTICS(1)
  Q8CUTE_TACTICS(2)
#undef Q8CUTE_TACTICS
#undef Q8CUTE_RUN
#undef Q8CUTE_LAUNCH
#define Q8CUTE_MMA_LAUNCH(ROWS, SUB, WARPS, KSPLIT)                                                      \
  if (rows == (ROWS) && cnt == 8 * (SUB) && threads == 32 * (WARPS)) {                                   \
    launch_mma<ROWS, SUB, WARPS, KSPLIT>(geometry, source, values, bases, output, pdl, prologue, signal,  \
                                         stamps, stream);                                                \
    return;                                                                                              \
  }
#define Q8CUTE_MMA_TACTICS(ROWS)                                                                         \
  Q8CUTE_MMA_LAUNCH(ROWS, 1, 1, 1)                                                                       \
  Q8CUTE_MMA_LAUNCH(ROWS, 1, 4, 4)                                                                       \
  Q8CUTE_MMA_LAUNCH(ROWS, 1, 8, 8)                                                                       \
  Q8CUTE_MMA_LAUNCH(ROWS, 2, 4, 2)                                                                       \
  Q8CUTE_MMA_LAUNCH(ROWS, 2, 8, 4)                                                                       \
  Q8CUTE_MMA_LAUNCH(ROWS, 4, 16, 4)
  Q8CUTE_MMA_TACTICS(3)
  Q8CUTE_MMA_TACTICS(4)
  Q8CUTE_MMA_TACTICS(5)
  Q8CUTE_MMA_TACTICS(6)
  Q8CUTE_MMA_TACTICS(7)
  Q8CUTE_MMA_TACTICS(8)
#undef Q8CUTE_MMA_TACTICS
#undef Q8CUTE_MMA_LAUNCH
  TORCH_CHECK(false, "unsupported Q8_0 cute GEMV geometry: rows=", rows, " columns per CTA=", cnt,
              " threads=", threads);
}

void check_geometry(const at::Tensor& source, const at::Tensor& values, const at::Tensor& bases,
                    const at::Tensor& output) {
  TORCH_CHECK(source.dim() == 2 && output.dim() == 2, "the Q8_0 cute GEMV takes two-dimensional source and output");
  const int rows = static_cast<int>(source.size(0));
  const int inner = static_cast<int>(source.size(1));
  const int columns = static_cast<int>(output.size(1));
  TORCH_CHECK(rows >= 1 && rows <= 8, "the Q8_0 cute GEMV decodes one to eight rows, got ", rows);
  TORCH_CHECK(output.size(0) == rows, "the Q8_0 cute GEMV output row count must match the source");
  TORCH_CHECK(inner % kBlockWeights == 0 && inner > 0, "the Q8_0 cute GEMV needs a 32-aligned inner dimension");
  TORCH_CHECK(columns > 0 && columns % kUnalignedColumns == 0,
              "the Q8_0 cute GEMV needs an 8-aligned output width");
  TORCH_CHECK(source.scalar_type() == at::kBFloat16 && output.scalar_type() == at::kBFloat16,
              "the Q8_0 cute GEMV reads and writes BF16");
  TORCH_CHECK(values.scalar_type() == at::kChar || values.scalar_type() == at::kByte,
              "the Q8_0 cute GEMV payload must be 8-bit storage");
  TORCH_CHECK(bases.scalar_type() == at::kHalf, "the Q8_0 cute GEMV block bases must be FP16");
  TORCH_CHECK(source.is_cuda() && values.is_cuda() && bases.is_cuda() && output.is_cuda(),
              "the Q8_0 cute GEMV runs on CUDA tensors");
  TORCH_CHECK(source.device() == values.device() && source.device() == bases.device()
                  && source.device() == output.device(),
              "the Q8_0 cute GEMV requires all operand tensors on the same CUDA device");
  TORCH_CHECK(source.is_contiguous() && values.is_contiguous() && bases.is_contiguous() && output.is_contiguous(),
              "the Q8_0 cute GEMV takes contiguous storage");
  TORCH_CHECK(values.numel() == static_cast<int64_t>(columns) * inner,
              "the Q8_0 cute GEMV payload size must match the projection geometry");
  TORCH_CHECK(bases.numel() == static_cast<int64_t>(inner / kBlockWeights) * columns,
              "the Q8_0 cute GEMV block base count must match the projection geometry");
}

// Launch one Q8_0 decode GEMV. `cnt` and `threads` select the prepared tactic,
// `pdl` enables the programmatic dependent launch, and `prologue` selects the work
// that runs before `griddepcontrol.wait`: bit 0 prefetches the first half of the
// inner blocks, bit 1 the second half, bit 2 the block bases, bit 3 loads the first
// cell of every thread into registers, bit 4 the second cell, and bit 5 stages the
// CTA's whole immutable Q8_0 slice into shared memory.
//
// The v6 pair tuning adds two launch-level knobs: `signal` places
// `griddepcontrol.launch_dependents` (0 after the stores, 1 after the last
// activation read, 2 at kernel entry) and `grid_cap` limits the CTA count, so a
// producer can leave SMs free for the prologue of its dependent. `stamps` is an
// optional four-word buffer that records entry, pre-wait, post-wait and exit of
// block 0; a prepared forward passes none.
//
// `splits` splits the inner dimension of the launch: `partials` is the FP32 plane of
// `tiles * splits * rows * CNT` values the splits of a tile publish, and `arrivals`
// the `tiles` monotonic counters that elect the CTA reducing them. The launch stays
// one launch, so no reduction kernel runs. A split launch keeps the streamed
// prologue, and it cannot be capped: it owns one column tile per CTA.
void q8_gemv(const at::Tensor& source, const at::Tensor& values, const at::Tensor& bases,
             const at::Tensor& output, int64_t cnt, int64_t threads, bool pdl, int64_t prologue,
             int64_t signal, int64_t grid_cap, int64_t stamps, int64_t splits, int64_t partials,
             int64_t arrivals, int64_t partial_count, int64_t arrival_count) {
  check_geometry(source, values, bases, output);
  const int rows = static_cast<int>(source.size(0));
  const int inner = static_cast<int>(source.size(1));
  const int columns = static_cast<int>(output.size(1));
  const int tile_columns = columns % kAlignedColumns == 0 ? kAlignedColumns : kUnalignedColumns;
  TORCH_CHECK(columns % cnt == 0, "the Q8_0 cute GEMV column count must be a multiple of the tactic columns");
  // One and two rows run the scalar launch, whose tactic is a column tile of eight
  // to 32 columns over 128 to 512 threads. Three to eight rows run the tensor-core
  // launch, whose tactic is one eight-column sub-tile per warp.
  if (rows <= 2) {
    TORCH_CHECK(cnt >= 8 && cnt <= 32 && threads % cnt == 0 && threads >= 64 && threads <= 512,
                "invalid Q8_0 cute GEMV tactic: ", cnt, " columns per CTA over ", threads, " threads");
    bool known = false;
    for (const auto& tactic : kTactics) known = known || (tactic[0] == cnt && tactic[1] == threads);
    TORCH_CHECK(known, "unprepared Q8_0 cute GEMV tactic: ", cnt, " columns per CTA over ", threads,
                " threads");
  } else {
    TORCH_CHECK(cnt % 8 == 0 && threads >= 32 && threads <= 512 && threads % 32 == 0,
                "the multi-row Q8_0 cute GEMV tactic is eight columns per sub-tile over warps of 32 "
                "threads, got ", cnt, " columns per CTA over ", threads, " threads");
    bool known = false;
    for (const auto& tactic : kMmaTactics) known = known || (tactic[0] == cnt && tactic[1] == threads);
    TORCH_CHECK(known, "unprepared multi-row Q8_0 cute GEMV tactic: ", cnt, " columns per CTA over ",
                threads, " threads");
    TORCH_CHECK((prologue & (8 | 16)) == 0,
                "the multi-row Q8_0 cute GEMV loads its fragments per inner step and has no cell preload");
    TORCH_CHECK(splits == 1, "the multi-row Q8_0 cute GEMV reduces complete columns per warp and does not split");
    TORCH_CHECK(grid_cap == 0, "the multi-row Q8_0 cute GEMV owns one column tile per CTA and cannot be capped");
  }
  TORCH_CHECK(prologue >= 0 && prologue < 64, "the Q8_0 cute GEMV prologue mask has six bits, got ", prologue);
  TORCH_CHECK((prologue & 16) == 0 || (prologue & 8) != 0,
              "PROLOGUE_CELL2 (bit 4) requires PROLOGUE_CELL (bit 3)");
  const c10::cuda::CUDAGuard device_guard(source.device());
  TORCH_CHECK(signal >= 0 && signal <= 2, "the Q8_0 cute GEMV signal placement is 0, 1 or 2, got ", signal);
  TORCH_CHECK(grid_cap >= 0, "the Q8_0 cute GEMV grid cap must not be negative, got ", grid_cap);
  TORCH_CHECK(splits >= 1 && splits <= 64, "the Q8_0 cute GEMV split count is one to 64, got ", splits);
  if (splits > 1) {
    TORCH_CHECK(partials != 0 && arrivals != 0,
                "a split-K Q8_0 cute GEMV needs the partial-sum and arrival workspace");
    const int64_t tiles = columns / cnt;
    TORCH_CHECK(partial_count >= tiles * splits * rows * cnt,
                "the split-K Q8_0 cute GEMV partial plane holds ", partial_count, " values, the geometry needs ",
                tiles * splits * rows * cnt);
    TORCH_CHECK(arrival_count >= tiles,
                "the split-K Q8_0 cute GEMV arrival counters hold ", arrival_count, " slots, the geometry needs ",
                tiles);
    TORCH_CHECK(grid_cap == 0, "a split-K Q8_0 cute GEMV owns one column tile per CTA and cannot be capped");
    TORCH_CHECK((prologue & 32) == 0, "the whole-slice stage covers one column tile and does not combine with splits");
    TORCH_CHECK(inner / kBlockWeights >= splits,
                "the inner dimension has ", inner / kBlockWeights, " blocks, fewer than the ", splits, " splits");
  }
  unsigned long long* stamps_pointer =
      stamps == 0 ? nullptr : reinterpret_cast<unsigned long long*>(static_cast<intptr_t>(stamps));
  dispatch_rows(rows, columns, inner, tile_columns, source.data_ptr(), values.data_ptr(), bases.data_ptr(),
                output.data_ptr(), static_cast<int>(cnt), static_cast<int>(threads), pdl ? 1 : 0,
                static_cast<int>(prologue), static_cast<int>(signal), static_cast<int>(grid_cap),
                static_cast<int>(splits), reinterpret_cast<float*>(static_cast<intptr_t>(partials)),
                reinterpret_cast<unsigned int*>(static_cast<intptr_t>(arrivals)), stamps_pointer,
                at::cuda::getCurrentCUDAStream());
}

// The workspace a split-K launch needs, in bytes: the FP32 partial plane of every
// split of every column tile, then the arrival counter of every tile.
std::vector<int64_t> split_workspace_shape(int64_t rows, int64_t columns, int64_t cnt, int64_t splits) {
  const int64_t tiles = columns / cnt;
  return {tiles * splits * rows * cnt, tiles};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("q8_gemv", &q8_gemv, "SM120 Q8_0 decode GEMV with a deep PDL prologue",
             pybind11::arg("source"), pybind11::arg("values"), pybind11::arg("bases"),
             pybind11::arg("output"), pybind11::arg("columns"), pybind11::arg("threads"),
             pybind11::arg("pdl"), pybind11::arg("prologue"), pybind11::arg("signal") = 0,
             pybind11::arg("grid_cap") = 0, pybind11::arg("stamps") = 0, pybind11::arg("splits") = 1,
             pybind11::arg("partials") = 0, pybind11::arg("arrivals") = 0,
             pybind11::arg("partial_count") = 0, pybind11::arg("arrival_count") = 0);
  module.def("split_workspace_shape", &split_workspace_shape,
             "the FP32 partial plane and arrival counter counts of a split-K launch",
             pybind11::arg("rows"), pybind11::arg("columns"), pybind11::arg("columns_per_cta"),
             pybind11::arg("splits"));
}

}  // namespace q8cute
