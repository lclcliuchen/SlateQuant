// Grouped projection over packed INT4 or INT8 activations and weights.

namespace {

__device__ __forceinline__ unsigned int pack_bytes(const unsigned char* codes,
                                                   int first, int width) {
  unsigned int lanes = 0;
#pragma unroll
  for (int lane = 0; lane < 4; ++lane) {
    if (first + lane < width) {
      lanes |= static_cast<unsigned int>(codes[first + lane]) << (8 * lane);
    }
  }
  return lanes;
}

__device__ __forceinline__ unsigned int signed_nibble_byte(
    const unsigned char* codes, int index) {
  const int nibble = (codes[index / 2] >> (4 * (index % 2))) & 15;
  return static_cast<unsigned int>((nibble ^ 8) - 8) & 255;
}

__device__ __forceinline__ unsigned int unpack_nibbles(
    const unsigned char* codes, int first, int width) {
  unsigned int lanes = 0;
#pragma unroll
  for (int lane = 0; lane < 4; ++lane) {
    const int index = first + lane;
    if (index < width) {
      lanes |= signed_nibble_byte(codes, index) << (8 * lane);
    }
  }
  return lanes;
}

template <bool a4>
__device__ __forceinline__ unsigned int activation_byte(
    const unsigned char* codes, int index) {
  return a4 ? signed_nibble_byte(codes, index) : codes[index];
}

template <bool a4>
__device__ __forceinline__ unsigned int masked_activations(
    const unsigned char* activations, const unsigned char* masks, int block,
    int width) {
  const int mask = (masks[block / 2] >> (4 * (block % 2))) & 15;
  const int first = __ffs(mask) - 1;
  const int second = __ffs(mask & (mask - 1)) - 1;
  const int base = block * 4;
  const unsigned int low = first >= 0 && base + first < width
                               ? activation_byte<a4>(activations, base + first)
                               : 0;
  const unsigned int high =
      second >= 0 && base + second < width
          ? activation_byte<a4>(activations, base + second)
          : 0;
  return low | (high << 8);
}

struct GroupSums {
  int dot;
  int weight_sum;
};

template <bool affine>
__device__ __forceinline__ void accumulate(GroupSums& sums, unsigned int input,
                                           unsigned int weight) {
  const int packed_weight = static_cast<int>(weight);
  sums.dot = __dp4a(static_cast<int>(input), packed_weight, sums.dot);
  if (affine) {
    sums.weight_sum = __dp4a(0x01010101, packed_weight, sums.weight_sum);
  }
}

template <bool a4, bool w4, bool sparse, bool affine>
__device__ __forceinline__ GroupSums
group_product(const unsigned char* activations, const unsigned char* weights,
              const unsigned char* masks, int width) {
  const int lane = threadIdx.x % warpSize;
  GroupSums sums{0, 0};
  if (sparse) {
    const int blocks = (width + 3) / 4;
    for (int block = 2 * lane; block < blocks; block += 2 * warpSize) {
      unsigned int input =
          masked_activations<a4>(activations, masks, block, width);
      if (block + 1 < blocks) {
        input |= masked_activations<a4>(activations, masks, block + 1, width)
                 << 16;
      }
      const unsigned int weight =
          w4 ? unpack_nibbles(weights, 2 * block, 2 * blocks)
             : pack_bytes(weights, 2 * block, 2 * blocks);
      accumulate<affine>(sums, input, weight);
    }
  } else {
    for (int index = 4 * lane; index < width; index += 4 * warpSize) {
      const unsigned int input = a4 ? unpack_nibbles(activations, index, width)
                                    : pack_bytes(activations, index, width);
      const unsigned int weight = w4 ? unpack_nibbles(weights, index, width)
                                     : pack_bytes(weights, index, width);
      accumulate<affine>(sums, input, weight);
    }
  }
  for (int distance = warpSize / 2; distance > 0; distance /= 2) {
    const int next_dot = __shfl_down_sync(0xffffffffu, sums.dot, distance);
    const int next_sum =
        affine ? __shfl_down_sync(0xffffffffu, sums.weight_sum, distance) : 0;
    if (lane + distance < warpSize) {
      sums.dot += next_dot;
      sums.weight_sum += next_sum;
    }
  }
  return sums;
}

struct PackedGroups {
  const unsigned char* activations;
  const float* activation_scales;
  const unsigned char* weights;
  const float* weight_scales;
  const unsigned char* masks;
  const int* zero_points;
  const float* minimums;
  long long rows;
  long long outputs;
  long long groups;
  int width;
  int packed_width;
  int bits;
  int activation_bits;
};

template <bool sparse, bool affine>
__device__ __forceinline__ GroupSums
group_products(const PackedGroups& tiles, const unsigned char* activation,
               const unsigned char* weight, const unsigned char* mask) {
  if (tiles.activation_bits == 4) {
    return tiles.bits == 4 ? group_product<true, true, sparse, affine>(
                                 activation, weight, mask, tiles.width)
                           : group_product<true, false, sparse, affine>(
                                 activation, weight, mask, tiles.width);
  }
  return tiles.bits == 4 ? group_product<false, true, sparse, affine>(
                               activation, weight, mask, tiles.width)
                         : group_product<false, false, sparse, affine>(
                               activation, weight, mask, tiles.width);
}

template <bool affine, bool min_offset>
__device__ __forceinline__ double scaled_group(const PackedGroups& tiles,
                                               GroupSums sums,
                                               long long activation_tile,
                                               long long weight_tile) {
  // The raw dot fits int32. The corrected dot can exceed it.
  const long long dot =
      affine ? static_cast<long long>(sums.dot) -
                   static_cast<long long>(tiles.zero_points[activation_tile]) *
                       sums.weight_sum
             : sums.dot;
  double product = static_cast<double>(dot) *
                   tiles.activation_scales[activation_tile] *
                   tiles.weight_scales[weight_tile];
  if (min_offset) {
    product += static_cast<double>(tiles.minimums[activation_tile]) *
               sums.weight_sum * tiles.weight_scales[weight_tile];
  }
  return product;
}

struct FusedOutput {
  float* result;
  const float* source;
  const long long* residual_columns;
  const float* residual_weight;
  const float* bias;
  long long row_stride;
  long long lane_stride;
  int residual_count;

  __device__ __forceinline__ void store(long long cell, long long row,
                                        long long column, int lane,
                                        double value) const {
    double residual = 0.0;
    if (residual_count != 0) {
      const auto* input_row = source + row * row_stride;
      const auto* weight_row = residual_weight + column * residual_count;
      for (int index = lane; index < residual_count; index += warpSize) {
        const long long source_column =
            residual_columns != nullptr ? residual_columns[index] : index;
        const double input = input_row[source_column * lane_stride];
        residual += input * weight_row[index];
      }
      for (int distance = warpSize / 2; distance > 0; distance /= 2) {
        const double next = __shfl_down_sync(0xffffffffu, residual, distance);
        if (lane + distance < warpSize) {
          residual += next;
        }
      }
    }
    if (lane == 0) {
      if (residual_count != 0) {
        value += residual;
      }
      if (bias != nullptr) {
        value += bias[column];
      }
      result[cell] = static_cast<float>(value);
    }
  }
};

constexpr int kTileRows = 4;
constexpr int kTileColumns = 32;
constexpr int kTileWords = 16;
constexpr int kTileThreads = kTileRows * kTileColumns;

template <int blocks_per_word>
struct TileBuffers {
  static constexpr int blocks = blocks_per_word;
  static constexpr int activation_words = kTileWords * blocks;
  unsigned int activations[kTileRows][activation_words];
  // The extra column keeps transposed stores from landing in one bank.
  unsigned int weights[kTileWords][kTileColumns + 1];
  int weight_sums[kTileColumns];
};

using DenseTile = TileBuffers<1>;

struct SparseTile : TileBuffers<2> {
  unsigned int selectors[kTileWords][kTileColumns + 1];
};

static_assert(sizeof(DenseTile) == 2496, "Update the dense tile memory budget");
static_assert(sizeof(SparseTile) == 4864,
              "Update the sparse tile memory budget");

__device__ __forceinline__ unsigned int read_packed_word(
    const unsigned char* codes, int first, int width, bool int4) {
  return int4 ? unpack_nibbles(codes, first, width)
              : pack_bytes(codes, first, width);
}

__device__ __forceinline__ void load_tile_weight(
    const PackedGroups& tiles, DenseTile& shared, long long column,
    long long group, int first_word, int word, int slot) {
  unsigned int value = 0;
  if (column < tiles.outputs) {
    const long long index = column * tiles.groups + group;
    value =
        read_packed_word(tiles.weights + index * tiles.packed_width,
                         4 * (first_word + word), tiles.width, tiles.bits == 4);
  }
  shared.weights[word][slot] = value;
}

__device__ __forceinline__ unsigned int pair_selectors(int mask, int offset) {
  const int first = __ffs(mask) - 1;
  const int second = __ffs(mask & (mask - 1)) - 1;
  // An absent high nibble selects bytes from the zero-padded second block.
  return static_cast<unsigned int>(offset + (first < 0 ? 0 : first)) |
         (static_cast<unsigned int>(offset + (second < 0 ? 0 : second)) << 4);
}

__device__ __forceinline__ void load_tile_weight(
    const PackedGroups& tiles, SparseTile& shared, long long column,
    long long group, int first_word, int word, int slot) {
  const int blocks = (tiles.width + 3) / 4;
  const int mask_width = (blocks + 1) / 2;
  const int pair = first_word + word;
  unsigned int value = 0;
  unsigned int selectors = 0;
  if (column < tiles.outputs && pair < mask_width) {
    const long long index = column * tiles.groups + group;
    const int mask = tiles.masks[index * mask_width + pair];
    selectors =
        pair_selectors(mask & 15, 0) | (pair_selectors(mask >> 4, 4) << 8);
    value = read_packed_word(tiles.weights + index * tiles.packed_width,
                             4 * pair, 2 * blocks, tiles.bits == 4);
  }
  shared.weights[word][slot] = value;
  shared.selectors[word][slot] = selectors;
}

template <typename Tile>
__device__ __forceinline__ void load_tile(const PackedGroups& tiles,
                                          Tile& shared, long long row_start,
                                          long long column_start,
                                          long long group, int first_word,
                                          int words, int thread) {
  if (thread < kTileRows * Tile::activation_words &&
      thread % Tile::activation_words < Tile::blocks * words) {
    const int row = thread / Tile::activation_words;
    const int word = thread % Tile::activation_words;
    unsigned int value = 0;
    if (row_start + row < tiles.rows) {
      const bool a4 = tiles.activation_bits == 4;
      const int bytes = a4 ? (tiles.width + 1) / 2 : tiles.width;
      const long long index = (row_start + row) * tiles.groups + group;
      value = read_packed_word(tiles.activations + index * bytes,
                               4 * (Tile::blocks * first_word + word),
                               tiles.width, a4);
    }
    shared.activations[row][word] = value;
  }
  for (int slot = thread; slot < kTileColumns * kTileWords;
       slot += kTileThreads) {
    const int column = slot / kTileWords;
    const int word = slot % kTileWords;
    if (word < words) {
      load_tile_weight(tiles, shared, column_start + column, group, first_word,
                       word, column);
    }
  }
}

__device__ __forceinline__ unsigned int tile_activation(const DenseTile& shared,
                                                        int row, int,
                                                        int word) {
  return shared.activations[row][word];
}

__device__ __forceinline__ unsigned int tile_activation(
    const SparseTile& shared, int row, int column, int word) {
  return __byte_perm(shared.activations[row][2 * word],
                     shared.activations[row][2 * word + 1],
                     shared.selectors[word][column]);
}

template <bool affine, typename Tile>
__device__ __forceinline__ void accumulate_tile(const Tile& shared, int row,
                                                int column, int words,
                                                GroupSums& sums) {
#pragma unroll 4
  for (int word = 0; word < words; ++word) {
    const int weight = static_cast<int>(shared.weights[word][column]);
    sums.dot =
        __dp4a(static_cast<int>(tile_activation(shared, row, column, word)),
               weight, sums.dot);
    if (affine && row == 0) {
      sums.weight_sum = __dp4a(0x01010101, weight, sums.weight_sum);
    }
  }
}

template <bool affine, bool min_offset, bool fused, typename Tile>
__device__ __forceinline__ void project_tiles(const PackedGroups& tiles,
                                              Tile& shared, double* result,
                                              const FusedOutput* epilogue,
                                              double* tile_results) {
  const long long row_tiles = (tiles.rows + kTileRows - 1) / kTileRows;
  const long long column_tiles =
      (tiles.outputs + kTileColumns - 1) / kTileColumns;
  const int thread = threadIdx.x;
  const int row = thread / kTileColumns;
  const int column = thread % kTileColumns;
  const int depth = 4 * Tile::blocks;
  const int words = (tiles.width + depth - 1) / depth;

  for (long long tile = blockIdx.x; tile < row_tiles * column_tiles;
       tile += gridDim.x) {
    const long long row_start = tile / column_tiles * kTileRows;
    const long long column_start = tile % column_tiles * kTileColumns;
    const long long result_row = row_start + row;
    const long long result_column = column_start + column;
    const bool live = result_row < tiles.rows && result_column < tiles.outputs;
    double output = 0.0;
    for (long long group = 0; group < tiles.groups; ++group) {
      GroupSums sums{0, 0};
      for (int first = 0; first < words; first += kTileWords) {
        const int remaining = words - first;
        const int slice = remaining < kTileWords ? remaining : kTileWords;
        load_tile(tiles, shared, row_start, column_start, group, first, slice,
                  thread);
        __syncthreads();
        if (live) {
          accumulate_tile<affine>(shared, row, column, slice, sums);
        }
        __syncthreads();
      }
      if (affine) {
        if (row == 0) {
          shared.weight_sums[column] = sums.weight_sum;
        }
        __syncthreads();
        sums.weight_sum = shared.weight_sums[column];
      }
      if (live) {
        const long long activation_tile = result_row * tiles.groups + group;
        const long long weight_tile = result_column * tiles.groups + group;
        output += scaled_group<affine, min_offset>(tiles, sums, activation_tile,
                                                   weight_tile);
      }
    }
    if (fused) {
      if (epilogue->residual_count == 0) {
        if (live) {
          epilogue->store(result_row * tiles.outputs + result_column,
                          result_row, result_column, 0, output);
        }
      } else {
        tile_results[thread] = output;
        __syncthreads();
        // Switch from one thread per cell to one warp per cell so the
        // residual reduction has the same order as the untiled epilogue.
        for (int cell = thread / warpSize; cell < kTileThreads;
             cell += kTileThreads / warpSize) {
          const long long out_row = row_start + cell / kTileColumns;
          const long long out_column = column_start + cell % kTileColumns;
          if (out_row < tiles.rows && out_column < tiles.outputs) {
            epilogue->store(out_row * tiles.outputs + out_column, out_row,
                            out_column, thread % warpSize, tile_results[cell]);
          }
        }
        __syncthreads();
      }
    } else if (live) {
      result[result_row * tiles.outputs + result_column] = output;
    }
  }
}

template <bool fused, typename Tile>
__device__ __forceinline__ void dispatch_tiles(const PackedGroups& tiles,
                                               Tile& shared, double* result,
                                               const FusedOutput* epilogue,
                                               double* tile_results) {
  if (tiles.minimums != nullptr) {
    project_tiles<true, true, fused>(tiles, shared, result, epilogue,
                                     tile_results);
  } else if (tiles.zero_points != nullptr) {
    project_tiles<true, false, fused>(tiles, shared, result, epilogue,
                                      tile_results);
  } else {
    project_tiles<false, false, fused>(tiles, shared, result, epilogue,
                                       tile_results);
  }
}

struct GroupOutput {
  double* result;

  __device__ __forceinline__ void store(long long cell, long long, long long,
                                        int lane, double value) const {
    if (lane == 0) {
      result[cell] = value;
    }
  }
};

template <bool sparse, bool affine, bool min_offset = false, typename Output>
__device__ __forceinline__ void project(const PackedGroups& tiles,
                                        const Output& epilogue) {
  const int warps_per_block = blockDim.x / warpSize;
  const int lane = threadIdx.x % warpSize;
  const long long start = static_cast<long long>(blockIdx.x) * warps_per_block +
                          threadIdx.x / warpSize;
  const long long stride = static_cast<long long>(gridDim.x) * warps_per_block;
  const int mask_width = (tiles.width + 7) / 8;
  const int activation_bytes =
      tiles.activation_bits == 4 ? (tiles.width + 1) / 2 : tiles.width;
  for (long long cell = start; cell < tiles.rows * tiles.outputs;
       cell += stride) {
    const long long row = cell / tiles.outputs;
    const long long column = cell % tiles.outputs;
    double output = 0.0;
    for (long long group = 0; group < tiles.groups; ++group) {
      const long long activation_tile = row * tiles.groups + group;
      const long long weight_tile = column * tiles.groups + group;
      const auto* activation =
          tiles.activations + activation_tile * activation_bytes;
      const auto* weight = tiles.weights + weight_tile * tiles.packed_width;
      const auto* mask =
          sparse ? tiles.masks + weight_tile * mask_width : nullptr;
      const GroupSums sums =
          group_products<sparse, affine>(tiles, activation, weight, mask);
      if (lane == 0) {
        output += scaled_group<affine, min_offset>(tiles, sums, activation_tile,
                                                   weight_tile);
      }
    }
    epilogue.store(cell, row, column, lane, output);
  }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 900
constexpr int kMmaRows = 16;
constexpr int kMmaColumns = 8;
constexpr int kMmaDepth = 64;
constexpr int kMmaInt8Depth = 32;
constexpr int kMmaCells = kMmaRows * kMmaColumns;

__device__ __forceinline__ unsigned int mma_fragment(const unsigned char* codes,
                                                     int first, int width) {
  const int lanes = width - first;
  if (codes == nullptr || lanes <= 0) {
    return 0;
  }
  const int byte = first / 2;
  if (lanes >= 8) {
    // A group can have an odd byte stride, so load without a word alignment
    // requirement. The low nibble represents the first element.
    return pack_bytes(codes, byte, byte + 4);
  }
  return pack_bytes(codes, byte, (width + 1) / 2) &
         (0xffffffffu >> (32 - 4 * lanes));
}

struct MmaFragments {
  unsigned int activation[4];
  unsigned int weight[2];
};

template <bool int4>
__device__ __forceinline__ unsigned int dense_mma_fragment(
    const unsigned char* codes, int first, int width) {
  if (int4) {
    return mma_fragment(codes, first, width);
  }
  return codes == nullptr ? 0 : pack_bytes(codes, first, width);
}

template <bool int4>
__device__ __forceinline__ MmaFragments
mma_fragments(const unsigned char* upper, const unsigned char* lower,
              const unsigned char* weight, int first, int width, int lane) {
  // Both PTX shapes assign each lane pieces of two A rows and one B column.
  // A fragment register holds four signed bytes or eight signed nibbles.
  constexpr int cells = int4 ? 8 : 4;
  const int k = first + (lane % 4) * cells;
  const int second = k + 4 * cells;
  return {{dense_mma_fragment<int4>(upper, k, width),
           dense_mma_fragment<int4>(lower, k, width),
           dense_mma_fragment<int4>(upper, second, width),
           dense_mma_fragment<int4>(lower, second, width)},
          {dense_mma_fragment<int4>(weight, k, width),
           dense_mma_fragment<int4>(weight, second, width)}};
}

__device__ __forceinline__ void mma_accumulate(const MmaFragments& fragments,
                                               int (&dots)[4]) {
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+r"(dots[0]), "+r"(dots[1]), "+r"(dots[2]), "+r"(dots[3])
      : "r"(fragments.activation[0]), "r"(fragments.activation[1]),
        "r"(fragments.activation[2]), "r"(fragments.activation[3]),
        "r"(fragments.weight[0]), "r"(fragments.weight[1]));
}

__device__ __forceinline__ void mma_accumulate_s8(const MmaFragments& fragments,
                                                  int (&dots)[4]) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+r"(dots[0]), "+r"(dots[1]), "+r"(dots[2]), "+r"(dots[3])
      : "r"(fragments.activation[0]), "r"(fragments.activation[1]),
        "r"(fragments.activation[2]), "r"(fragments.activation[3]),
        "r"(fragments.weight[0]), "r"(fragments.weight[1]));
}

__device__ __forceinline__ unsigned int biased_nibble_pairs(unsigned int word) {
  constexpr unsigned int low_nibbles = 0x0f0f0f0fu;
  const unsigned int biased = word ^ 0x88888888u;
  return (biased & low_nibbles) + ((biased >> 4) & low_nibbles);
}

__device__ __forceinline__ const unsigned char* mma_group(
    const unsigned char* codes, long long item, long long items,
    long long group, long long groups, int stride) {
  return item < items ? codes + (item * groups + group) * stride : nullptr;
}

template <bool fused, bool transposed>
__device__ __forceinline__ void store_mma_tile(
    const PackedGroups& tiles, long long row_start, long long column_start,
    const double (&values)[4], double* result, const FusedOutput* epilogue,
    double* tile_results) {
  constexpr int row_count = transposed ? kMmaColumns : kMmaRows;
  constexpr int column_count = transposed ? kMmaRows : kMmaColumns;
  const int lane = threadIdx.x % warpSize;
#pragma unroll
  for (int cell = 0; cell < 4; ++cell) {
    const int m = lane / 4 + 8 * (cell / 2);
    const int n = 2 * (lane % 4) + cell % 2;
    const int out_row = transposed ? n : m;
    const int out_column = transposed ? m : n;
    const long long row = row_start + out_row;
    const long long column = column_start + out_column;
    if (row < tiles.rows && column < tiles.outputs) {
      if (!fused) {
        result[row * tiles.outputs + column] = values[cell];
      } else if (tile_results == nullptr) {
        epilogue->store(row * tiles.outputs + column, row, column, 0,
                        values[cell]);
      } else {
        tile_results[out_row * column_count + out_column] = values[cell];
      }
    }
  }
  if (fused && tile_results != nullptr) {
    // Each warp owns its scratch slice. In real output order, the same lanes
    // then apply the usual residual reduction to one output at a time.
    __syncwarp();
    for (int out_row = 0;
         out_row < row_count && row_start + out_row < tiles.rows; ++out_row) {
      const long long row = row_start + out_row;
      for (int out_column = 0; out_column < column_count &&
                               column_start + out_column < tiles.outputs;
           ++out_column) {
        const long long column = column_start + out_column;
        const double value =
            lane == 0 ? tile_results[out_row * column_count + out_column] : 0.0;
        epilogue->store(row * tiles.outputs + column, row, column, lane, value);
      }
    }
    __syncwarp();
  }
}

template <bool affine, bool min_offset = false, bool fused = false,
          bool int4 = true>
__device__ __forceinline__ void project_mma(
    const PackedGroups& tiles, double* result,
    const FusedOutput* epilogue = nullptr, double* tile_results = nullptr) {
  const int lane = threadIdx.x % warpSize;
  const int warps = blockDim.x / warpSize;
  const long long start =
      static_cast<long long>(blockIdx.x) * warps + threadIdx.x / warpSize;
  const long long stride = static_cast<long long>(gridDim.x) * warps;
  const long long row_tiles = (tiles.rows + kMmaRows - 1) / kMmaRows;
  const long long column_tiles =
      (tiles.outputs + kMmaColumns - 1) / kMmaColumns;
  constexpr int depth = int4 ? kMmaDepth : kMmaInt8Depth;

  for (long long tile = start; tile < row_tiles * column_tiles;
       tile += stride) {
    const long long row_start = tile / column_tiles * kMmaRows;
    const long long first_row = row_start + lane / 4;
    const long long first_column = tile % column_tiles * kMmaColumns;
    const long long weight_column = first_column + lane / 4;
    const long long result_column = first_column + 2 * (lane % 4);
    double outputs[4]{};
    for (long long group = 0; group < tiles.groups; ++group) {
      const auto* upper = mma_group(tiles.activations, first_row, tiles.rows,
                                    group, tiles.groups, tiles.packed_width);
      const auto* lower =
          mma_group(tiles.activations, first_row + 8, tiles.rows, group,
                    tiles.groups, tiles.packed_width);
      const auto* weight =
          mma_group(tiles.weights, weight_column, tiles.outputs, group,
                    tiles.groups, tiles.packed_width);
      int dots[4]{};
      int weight_sum = 0;
      // Even the lanes of a partial tile participate in every warp MMA.
      // Packed weights reserve -128, so even a full INT8 group is bounded by
      // 131072 * 128 * 127. Apply the wider zero-point correction afterward.
      for (int k = 0; k < tiles.width; k += depth) {
        const auto fragments =
            mma_fragments<int4>(upper, lower, weight, k, tiles.width, lane);
        if (int4) {
          mma_accumulate(fragments, dots);
          if (affine) {
            // Each byte holds four biased nibbles whose sum is at most 60.
            // Subtract the bias for all sixteen codes, including padding.
            const unsigned int biased_weights =
                biased_nibble_pairs(fragments.weight[0]) +
                biased_nibble_pairs(fragments.weight[1]);
            weight_sum = __dp4a(0x01010101, static_cast<int>(biased_weights),
                                weight_sum - 128);
          }
        } else {
          mma_accumulate_s8(fragments, dots);
          if (affine) {
            weight_sum = __dp4a(
                0x01010101, static_cast<int>(fragments.weight[0]), weight_sum);
            weight_sum = __dp4a(
                0x01010101, static_cast<int>(fragments.weight[1]), weight_sum);
          }
        }
      }
      int weight_sums[2]{};
      if (affine) {
        // A quartet owns one B column. The two C columns owned by this
        // lane obtain their sums from the corresponding B quartets.
        weight_sum += __shfl_xor_sync(0xffffffffu, weight_sum, 1);
        weight_sum += __shfl_xor_sync(0xffffffffu, weight_sum, 2);
        const int first_source = 8 * (lane % 4);
        weight_sums[0] = __shfl_sync(0xffffffffu, weight_sum, first_source);
        weight_sums[1] = __shfl_sync(0xffffffffu, weight_sum, first_source + 4);
      }
#pragma unroll
      for (int cell = 0; cell < 4; ++cell) {
        const long long row = first_row + (cell / 2) * 8;
        const long long column = result_column + cell % 2;
        if (row < tiles.rows && column < tiles.outputs) {
          outputs[cell] += scaled_group<affine, min_offset>(
              tiles, {dots[cell], weight_sums[cell % 2]},
              row * tiles.groups + group, column * tiles.groups + group);
        }
      }
    }
    store_mma_tile<fused, false>(tiles, row_start, first_column, outputs,
                                 result, epilogue, tile_results);
  }
}

template <bool fused, bool int4 = true>
__device__ __forceinline__ void dispatch_mma(const PackedGroups& tiles,
                                             double* result,
                                             const FusedOutput* epilogue,
                                             double* tile_results) {
  if (tiles.minimums != nullptr) {
    project_mma<true, true, fused, int4>(tiles, result, epilogue, tile_results);
  } else if (tiles.zero_points != nullptr) {
    project_mma<true, false, fused, int4>(tiles, result, epilogue,
                                          tile_results);
  } else {
    project_mma<false, false, fused, int4>(tiles, result, epilogue,
                                           tile_results);
  }
}

__device__ __forceinline__ unsigned int sparse_mask_byte(
    const unsigned char* masks, int first_block, int blocks) {
  if (masks == nullptr || first_block >= blocks) {
    return 0x33u;
  }
  const unsigned int word = masks[first_block / 2];
  return first_block + 1 < blocks ? word : (word & 15u) | 0x30u;
}

__device__ __forceinline__ bool valid_sparse_nibble(unsigned int mask) {
  constexpr unsigned int valid =
      (1u << 3) | (1u << 5) | (1u << 6) | (1u << 9) | (1u << 10) | (1u << 12);
  return (valid >> mask) & 1u;
}

__device__ __forceinline__ unsigned int sparse_selector(unsigned int mask) {
  if (!valid_sparse_nibble(mask)) {
    // Keep hardware metadata defined even for a post-validation mask change.
    return 4u;
  }
  const unsigned int lower = __ffs(mask) - 1;
  const unsigned int upper = __ffs(mask & (mask - 1)) - 1;
  return lower | (upper << 2);
}

__device__ __forceinline__ unsigned int sparse_metadata_s8(
    const unsigned char* masks, int first, int blocks) {
  unsigned int metadata = 0;
#pragma unroll
  for (int pair = 0; pair < 4; ++pair) {
    const unsigned int word =
        sparse_mask_byte(masks, first / 4 + 2 * pair, blocks);
    const unsigned int selectors =
        sparse_selector(word & 15u) | (sparse_selector(word >> 4) << 4);
    metadata |= selectors << (8 * pair);
  }
  return metadata;
}

__device__ __forceinline__ bool sparse_metadata_s4(const unsigned char* masks,
                                                   int first, int blocks,
                                                   unsigned int& metadata) {
  bool paired = true;
  metadata = 0;
#pragma unroll
  for (int pair = 0; pair < 8; ++pair) {
    const unsigned int word =
        sparse_mask_byte(masks, first / 4 + 2 * pair, blocks);
    const unsigned int low = word & 15u;
    const unsigned int high = word >> 4;
    paired &= (low == 3u || low == 12u) && (high == 3u || high == 12u);
    // INT4 metadata chooses two adjacent pairs within each eight-code block.
    const unsigned int selectors =
        (low == 12u ? 1u : 0u) | ((high == 12u ? 3u : 2u) << 2);
    metadata |= selectors << (4 * pair);
  }
  return paired;
}

__device__ __forceinline__ unsigned int sparse_word_s8(
    const unsigned char* weights, const unsigned char* masks, int first,
    int blocks, bool load_nibbles) {
  if (weights == nullptr) {
    return 0;
  }
  const unsigned int word =
      read_packed_word(weights, first / 2, blocks * 2, load_nibbles);
  const unsigned int lanes = sparse_mask_byte(masks, first / 4, blocks);
  const unsigned int low = valid_sparse_nibble(lanes & 15u) ? 0x0000ffffu : 0;
  const unsigned int high = valid_sparse_nibble(lanes >> 4) ? 0xffff0000u : 0;
  return word & (low | high);
}

__device__ __forceinline__ void sparse_mma_s4(const unsigned int (&weights)[2],
                                              const unsigned int (&input)[2],
                                              unsigned int metadata,
                                              int (&dots)[4]) {
  asm volatile(
      "mma.sp.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
      "{%0, %1, %2, %3}, {%4, %5}, {%6, %7}, {%0, %1, %2, %3}, %8, 0;"
      : "+r"(dots[0]), "+r"(dots[1]), "+r"(dots[2]), "+r"(dots[3])
      : "r"(weights[0]), "r"(weights[1]), "r"(input[0]), "r"(input[1]),
        "r"(metadata));
}

__device__ __forceinline__ void sparse_mma_s8(const unsigned int (&weights)[4],
                                              const unsigned int (&input)[4],
                                              unsigned int metadata,
                                              int (&dots)[4]) {
  asm volatile(
      "mma.sp.sync.aligned.m16n8k64.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9, %10, %11}, "
      "{%0, %1, %2, %3}, %12, 0;"
      : "+r"(dots[0]), "+r"(dots[1]), "+r"(dots[2]), "+r"(dots[3])
      : "r"(weights[0]), "r"(weights[1]), "r"(weights[2]), "r"(weights[3]),
        "r"(input[0]), "r"(input[1]), "r"(input[2]), "r"(input[3]),
        "r"(metadata));
}

template <bool affine, bool min_offset = false, bool fused = false>
__device__ __forceinline__ void project_sparse_mma(
    const PackedGroups& tiles, double* result,
    const FusedOutput* epilogue = nullptr, double* tile_results = nullptr) {
  // Hardware sparsity is on operand A, so compute weights * activations^T.
  const int lane = threadIdx.x % warpSize;
  const int quartet = lane / 4;
  const int member = lane % 4;
  const int warps = blockDim.x / warpSize;
  const long long start =
      static_cast<long long>(blockIdx.x) * warps + threadIdx.x / warpSize;
  const long long stride = static_cast<long long>(gridDim.x) * warps;
  const long long row_tiles = (tiles.rows + kMmaColumns - 1) / kMmaColumns;
  const long long column_tiles = (tiles.outputs + kMmaRows - 1) / kMmaRows;
  const int blocks = (tiles.width + 3) / 4;
  const bool a4 = tiles.activation_bits == 4;
  const bool w4 = tiles.bits == 4;
  const int activation_bytes = a4 ? (tiles.width + 1) / 2 : tiles.width;
  const int mask_bytes = (blocks + 1) / 2;

  for (long long tile = start; tile < row_tiles * column_tiles;
       tile += stride) {
    const long long activation_start = tile / column_tiles * kMmaColumns;
    const long long column_start = tile % column_tiles * kMmaRows;
    const long long first_weight = column_start + quartet;
    const long long result_row = activation_start + 2 * member;
    double output[4]{};
    for (long long group = 0; group < tiles.groups; ++group) {
      const auto* activation =
          mma_group(tiles.activations, activation_start + quartet, tiles.rows,
                    group, tiles.groups, activation_bytes);
      const unsigned char* weights[2];
      const unsigned char* masks[2];
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const long long column = first_weight + 8 * half;
        weights[half] = mma_group(tiles.weights, column, tiles.outputs, group,
                                  tiles.groups, tiles.packed_width);
        masks[half] = mma_group(tiles.masks, column, tiles.outputs, group,
                                tiles.groups, mask_bytes);
      }
      int dots[4]{};
      int sums[2]{};
      for (int k = 0; k < tiles.width; k += kMmaDepth) {
        unsigned int metadata = 0x88888888u;
        bool paired = true;
        if (a4 && w4 && member < 2) {
          paired = sparse_metadata_s4(masks[member], k, blocks, metadata);
        }
        if (a4 && w4 && __all_sync(0xffffffffu, paired)) {
          const int weight_first = k / 2 + 8 * member;
          const int input_first = k + 8 * member;
          const unsigned int a[2] = {
              mma_fragment(weights[0], weight_first, 2 * blocks),
              mma_fragment(weights[1], weight_first, 2 * blocks)};
          const unsigned int b[2] = {
              mma_fragment(activation, input_first, tiles.width),
              mma_fragment(activation, input_first + 32, tiles.width)};
          sparse_mma_s4(a, b, metadata, dots);
          if (affine) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
              sums[half] = __dp4a(
                  0x01010101, static_cast<int>(biased_nibble_pairs(a[half])),
                  sums[half] - 64);
            }
          }
        } else {
          const int weight_first = k + 8 * member;
          const int input_first = k + 4 * member;
          const unsigned int a[4] = {
              sparse_word_s8(weights[0], masks[0], weight_first, blocks, w4),
              sparse_word_s8(weights[1], masks[1], weight_first, blocks, w4),
              sparse_word_s8(weights[0], masks[0], weight_first + 32, blocks,
                             w4),
              sparse_word_s8(weights[1], masks[1], weight_first + 32, blocks,
                             w4)};
          unsigned int b[4]{};
          if (activation != nullptr) {
#pragma unroll
            for (int index = 0; index < 4; ++index) {
              b[index] = read_packed_word(activation, input_first + 16 * index,
                                          tiles.width, a4);
            }
          }
          metadata = sparse_metadata_s8(masks[member % 2],
                                        k + 32 * (member / 2), blocks);
          sparse_mma_s8(a, b, metadata, dots);
          if (affine) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
              sums[half] =
                  __dp4a(0x01010101, static_cast<int>(a[half]), sums[half]);
              sums[half] =
                  __dp4a(0x01010101, static_cast<int>(a[half + 2]), sums[half]);
            }
          }
        }
      }
      if (affine) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          sums[half] += __shfl_xor_sync(0xffffffffu, sums[half], 1);
          sums[half] += __shfl_xor_sync(0xffffffffu, sums[half], 2);
        }
      }
#pragma unroll
      for (int cell = 0; cell < 4; ++cell) {
        const long long row = result_row + cell % 2;
        const long long column = first_weight + 8 * (cell / 2);
        if (row < tiles.rows && column < tiles.outputs) {
          output[cell] += scaled_group<affine, min_offset>(
              tiles, {dots[cell], sums[cell / 2]}, row * tiles.groups + group,
              column * tiles.groups + group);
        }
      }
    }
    store_mma_tile<fused, true>(tiles, activation_start, column_start, output,
                                result, epilogue, tile_results);
  }
}

template <bool fused>
__device__ __forceinline__ void dispatch_sparse_mma(const PackedGroups& tiles,
                                                    double* result,
                                                    const FusedOutput* epilogue,
                                                    double* tile_results) {
  if (tiles.minimums != nullptr) {
    project_sparse_mma<true, true, fused>(tiles, result, epilogue,
                                          tile_results);
  } else if (tiles.zero_points != nullptr) {
    project_sparse_mma<true, false, fused>(tiles, result, epilogue,
                                           tile_results);
  } else {
    project_sparse_mma<false, false, fused>(tiles, result, epilogue,
                                            tile_results);
  }
}
#endif

template <bool sparse, typename Output>
__device__ __forceinline__ void dispatch_grouped(const PackedGroups& tiles,
                                                 const Output& epilogue) {
  if (tiles.minimums != nullptr) {
    project<sparse, true, true>(tiles, epilogue);
  } else if (tiles.zero_points != nullptr) {
    project<sparse, true>(tiles, epilogue);
  } else {
    project<sparse, false>(tiles, epilogue);
  }
}

}  // namespace

extern "C" __global__ void slatequant_tiled_dense_projection(
    const unsigned char* activations, const float* activation_scales,
    const unsigned char* weights, const float* weight_scales, double* result,
    const int* zero_points, const float* minimums, long long rows,
    long long outputs, long long groups, int width, int packed_width, int bits,
    int activation_bits) {
  __shared__ DenseTile shared;
  const PackedGroups tiles{
      activations, activation_scales, weights, weight_scales,  nullptr,
      zero_points, minimums,          rows,    outputs,        groups,
      width,       packed_width,      bits,    activation_bits};
  dispatch_tiles<false>(tiles, shared, result, nullptr, nullptr);
}

extern "C" __global__ void slatequant_tiled_sparse_projection(
    const unsigned char* activations, const float* activation_scales,
    const unsigned char* weights, const float* weight_scales, double* result,
    const unsigned char* masks, const int* zero_points, const float* minimums,
    long long rows, long long outputs, long long groups, int width,
    int packed_width, int bits, int activation_bits) {
  __shared__ SparseTile shared;
  const PackedGroups tiles{
      activations, activation_scales, weights, weight_scales,  masks,
      zero_points, minimums,          rows,    outputs,        groups,
      width,       packed_width,      bits,    activation_bits};
  dispatch_tiles<false>(tiles, shared, result, nullptr, nullptr);
}

extern "C" __global__ void slatequant_tiled_dense_fused_projection(
    const unsigned char* activations, const float* activation_scales,
    const unsigned char* weights, const float* weight_scales, float* result,
    const unsigned char* masks, const int* zero_points, const float* minimums,
    const float* residual_source, const long long* residual_columns,
    const float* residual_weight, const float* bias, long long rows,
    long long outputs, long long groups, int width, int packed_width, int bits,
    int activation_bits, long long row_stride, long long lane_stride,
    int residual_count) {
  __shared__ DenseTile shared;
  __shared__ double tile_results[kTileThreads];
  const PackedGroups tiles{
      activations, activation_scales, weights, weight_scales,  masks,
      zero_points, minimums,          rows,    outputs,        groups,
      width,       packed_width,      bits,    activation_bits};
  const FusedOutput epilogue{
      result, residual_source, residual_columns, residual_weight,
      bias,   row_stride,      lane_stride,      residual_count};
  dispatch_tiles<true>(tiles, shared, nullptr, &epilogue, tile_results);
}

extern "C" __global__ void slatequant_tiled_sparse_fused_projection(
    const unsigned char* activations, const float* activation_scales,
    const unsigned char* weights, const float* weight_scales, float* result,
    const unsigned char* masks, const int* zero_points, const float* minimums,
    const float* residual_source, const long long* residual_columns,
    const float* residual_weight, const float* bias, long long rows,
    long long outputs, long long groups, int width, int packed_width, int bits,
    int activation_bits, long long row_stride, long long lane_stride,
    int residual_count) {
  __shared__ SparseTile shared;
  __shared__ double tile_results[kTileThreads];
  const PackedGroups tiles{
      activations, activation_scales, weights, weight_scales,  masks,
      zero_points, minimums,          rows,    outputs,        groups,
      width,       packed_width,      bits,    activation_bits};
  const FusedOutput epilogue{
      result, residual_source, residual_columns, residual_weight,
      bias,   row_stride,      lane_stride,      residual_count};
  dispatch_tiles<true>(tiles, shared, nullptr, &epilogue, tile_results);
}

extern "C" __global__ void slatequant_grouped_projection(
    const unsigned char* activations, const float* activation_scales,
    const unsigned char* weights, const float* weight_scales, double* result,
    long long rows, long long outputs, long long groups, int width,
    int packed_width, int bits, int activation_bits) {
  project<false, false>({activations, activation_scales, weights, weight_scales,
                         nullptr, nullptr, nullptr, rows, outputs, groups,
                         width, packed_width, bits, activation_bits},
                        GroupOutput{result});
}

extern "C" __global__ void slatequant_mma_grouped_projection(
    const unsigned char* activations, const float* activation_scales,
    const unsigned char* weights, const float* weight_scales, double* result,
    const int* zero_points, const float* minimums, long long rows,
    long long outputs, long long groups, int width, int packed_width, int bits,
    int activation_bits) {
  const PackedGroups tiles{
      activations, activation_scales, weights, weight_scales,  nullptr,
      zero_points, minimums,          rows,    outputs,        groups,
      width,       packed_width,      bits,    activation_bits};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 900
  dispatch_mma<false>(tiles, result, nullptr, nullptr);
#else
  dispatch_grouped<false>(tiles, GroupOutput{result});
#endif
}

extern "C" __global__ void slatequant_mma_int8_grouped_projection(
    const unsigned char* activations, const float* activation_scales,
    const unsigned char* weights, const float* weight_scales, double* result,
    const int* zero_points, const float* minimums, long long rows,
    long long outputs, long long groups, int width, int packed_width, int bits,
    int activation_bits) {
  const PackedGroups tiles{
      activations, activation_scales, weights, weight_scales,  nullptr,
      zero_points, minimums,          rows,    outputs,        groups,
      width,       packed_width,      bits,    activation_bits};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 900
  dispatch_mma<false, false>(tiles, result, nullptr, nullptr);
#else
  dispatch_grouped<false>(tiles, GroupOutput{result});
#endif
}

extern "C" __global__ void slatequant_mma_sparse_projection(
    const unsigned char* activations, const float* activation_scales,
    const unsigned char* weights, const float* weight_scales, double* result,
    const unsigned char* masks, const int* zero_points, const float* minimums,
    long long rows, long long outputs, long long groups, int width,
    int packed_width, int bits, int activation_bits) {
  const PackedGroups tiles{
      activations, activation_scales, weights, weight_scales,  masks,
      zero_points, minimums,          rows,    outputs,        groups,
      width,       packed_width,      bits,    activation_bits};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 900
  dispatch_sparse_mma<false>(tiles, result, nullptr, nullptr);
#else
  dispatch_grouped<true>(tiles, GroupOutput{result});
#endif
}

extern "C" __global__ void slatequant_sparse_24_projection(
    const unsigned char* activations, const float* activation_scales,
    const unsigned char* weights, const float* weight_scales, double* result,
    const unsigned char* masks, long long rows, long long outputs,
    long long groups, int width, int packed_width, int bits,
    int activation_bits) {
  project<true, false>({activations, activation_scales, weights, weight_scales,
                        masks, nullptr, nullptr, rows, outputs, groups, width,
                        packed_width, bits, activation_bits},
                       GroupOutput{result});
}

extern "C" __global__ void slatequant_affine_grouped_projection(
    const unsigned char* activations, const float* activation_scales,
    const unsigned char* weights, const float* weight_scales, double* result,
    const int* zero_points, long long rows, long long outputs, long long groups,
    int width, int packed_width, int bits, int activation_bits) {
  project<false, true>({activations, activation_scales, weights, weight_scales,
                        nullptr, zero_points, nullptr, rows, outputs, groups,
                        width, packed_width, bits, activation_bits},
                       GroupOutput{result});
}

extern "C" __global__ void slatequant_affine_sparse_24_projection(
    const unsigned char* activations, const float* activation_scales,
    const unsigned char* weights, const float* weight_scales, double* result,
    const unsigned char* masks, const int* zero_points, long long rows,
    long long outputs, long long groups, int width, int packed_width, int bits,
    int activation_bits) {
  project<true, true>({activations, activation_scales, weights, weight_scales,
                       masks, zero_points, nullptr, rows, outputs, groups,
                       width, packed_width, bits, activation_bits},
                      GroupOutput{result});
}

extern "C" __global__ void slatequant_min_offset_grouped_projection(
    const unsigned char* activations, const float* activation_scales,
    const unsigned char* weights, const float* weight_scales, double* result,
    const int* zero_points, const float* minimums, long long rows,
    long long outputs, long long groups, int width, int packed_width, int bits,
    int activation_bits) {
  project<false, true, true>(
      {activations, activation_scales, weights, weight_scales, nullptr,
       zero_points, minimums, rows, outputs, groups, width, packed_width, bits,
       activation_bits},
      GroupOutput{result});
}

extern "C" __global__ void slatequant_min_offset_sparse_24_projection(
    const unsigned char* activations, const float* activation_scales,
    const unsigned char* weights, const float* weight_scales, double* result,
    const unsigned char* masks, const int* zero_points, const float* minimums,
    long long rows, long long outputs, long long groups, int width,
    int packed_width, int bits, int activation_bits) {
  project<true, true, true>(
      {activations, activation_scales, weights, weight_scales, masks,
       zero_points, minimums, rows, outputs, groups, width, packed_width, bits,
       activation_bits},
      GroupOutput{result});
}

extern "C" __global__ void slatequant_fused_grouped_projection(
    const unsigned char* activations, const float* activation_scales,
    const unsigned char* weights, const float* weight_scales, float* result,
    const unsigned char* masks, const int* zero_points, const float* minimums,
    const float* residual_source, const long long* residual_columns,
    const float* residual_weight, const float* bias, long long rows,
    long long outputs, long long groups, int width, int packed_width, int bits,
    int activation_bits, long long row_stride, long long lane_stride,
    int residual_count) {
  const PackedGroups tiles{
      activations, activation_scales, weights, weight_scales,  masks,
      zero_points, minimums,          rows,    outputs,        groups,
      width,       packed_width,      bits,    activation_bits};
  const FusedOutput epilogue{
      result, residual_source, residual_columns, residual_weight,
      bias,   row_stride,      lane_stride,      residual_count};
  if (masks != nullptr) {
    dispatch_grouped<true>(tiles, epilogue);
  } else {
    dispatch_grouped<false>(tiles, epilogue);
  }
}

extern "C" __global__ void slatequant_mma_fused_grouped_projection(
    const unsigned char* activations, const float* activation_scales,
    const unsigned char* weights, const float* weight_scales, float* result,
    const unsigned char* masks, const int* zero_points, const float* minimums,
    const float* residual_source, const long long* residual_columns,
    const float* residual_weight, const float* bias, long long rows,
    long long outputs, long long groups, int width, int packed_width, int bits,
    int activation_bits, long long row_stride, long long lane_stride,
    int residual_count) {
  const PackedGroups tiles{
      activations, activation_scales, weights, weight_scales,  masks,
      zero_points, minimums,          rows,    outputs,        groups,
      width,       packed_width,      bits,    activation_bits};
  const FusedOutput epilogue{
      result, residual_source, residual_columns, residual_weight,
      bias,   row_stride,      lane_stride,      residual_count};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 900
  extern __shared__ double scratch[];
  double* tile_results = residual_count != 0
                             ? scratch + (threadIdx.x / warpSize) * kMmaCells
                             : nullptr;
  dispatch_mma<true>(tiles, nullptr, &epilogue, tile_results);
#else
  dispatch_grouped<false>(tiles, epilogue);
#endif
}

extern "C" __global__ void slatequant_mma_int8_fused_projection(
    const unsigned char* activations, const float* activation_scales,
    const unsigned char* weights, const float* weight_scales, float* result,
    const unsigned char* masks, const int* zero_points, const float* minimums,
    const float* residual_source, const long long* residual_columns,
    const float* residual_weight, const float* bias, long long rows,
    long long outputs, long long groups, int width, int packed_width, int bits,
    int activation_bits, long long row_stride, long long lane_stride,
    int residual_count) {
  const PackedGroups tiles{
      activations, activation_scales, weights, weight_scales,  masks,
      zero_points, minimums,          rows,    outputs,        groups,
      width,       packed_width,      bits,    activation_bits};
  const FusedOutput epilogue{
      result, residual_source, residual_columns, residual_weight,
      bias,   row_stride,      lane_stride,      residual_count};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 900
  extern __shared__ double scratch[];
  double* tile_results = residual_count != 0
                             ? scratch + (threadIdx.x / warpSize) * kMmaCells
                             : nullptr;
  dispatch_mma<true, false>(tiles, nullptr, &epilogue, tile_results);
#else
  dispatch_grouped<false>(tiles, epilogue);
#endif
}

extern "C" __global__ void slatequant_mma_sparse_fused_projection(
    const unsigned char* activations, const float* activation_scales,
    const unsigned char* weights, const float* weight_scales, float* result,
    const unsigned char* masks, const int* zero_points, const float* minimums,
    const float* residual_source, const long long* residual_columns,
    const float* residual_weight, const float* bias, long long rows,
    long long outputs, long long groups, int width, int packed_width, int bits,
    int activation_bits, long long row_stride, long long lane_stride,
    int residual_count) {
  const PackedGroups tiles{
      activations, activation_scales, weights, weight_scales,  masks,
      zero_points, minimums,          rows,    outputs,        groups,
      width,       packed_width,      bits,    activation_bits};
  const FusedOutput epilogue{
      result, residual_source, residual_columns, residual_weight,
      bias,   row_stride,      lane_stride,      residual_count};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 900
  extern __shared__ double scratch[];
  double* tile_results = residual_count != 0
                             ? scratch + (threadIdx.x / warpSize) * kMmaCells
                             : nullptr;
  dispatch_sparse_mma<true>(tiles, nullptr, &epilogue, tile_results);
#else
  dispatch_grouped<true>(tiles, epilogue);
#endif
}
