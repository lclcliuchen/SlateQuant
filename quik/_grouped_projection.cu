// Packed INT4 or INT8 activations and weights. Each warp computes one output
// at a time.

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

constexpr int kDenseRows = 4;
constexpr int kDenseColumns = 32;
constexpr int kDenseWords = 16;
constexpr int kDenseThreads = kDenseRows * kDenseColumns;

struct DenseTile {
  unsigned int activations[kDenseRows][kDenseWords];
  // The extra column keeps transposed stores from landing in one bank.
  unsigned int weights[kDenseWords][kDenseColumns + 1];
  int weight_sums[kDenseColumns];
};

static_assert(sizeof(DenseTile) == 2496, "Update the dense tile memory budget");

__device__ __forceinline__ unsigned int read_dense_word(
    const unsigned char* codes, int first, int width, bool int4) {
  return int4 ? unpack_nibbles(codes, first, width)
              : pack_bytes(codes, first, width);
}

__device__ __forceinline__ void load_dense_tile(
    const PackedGroups& tiles, DenseTile& shared, long long row_start,
    long long column_start, long long group, int first_word, int thread) {
  if (thread < kDenseRows * kDenseWords) {
    const int row = thread / kDenseWords;
    const int word = thread % kDenseWords;
    unsigned int value = 0;
    if (row_start + row < tiles.rows) {
      const bool a4 = tiles.activation_bits == 4;
      const int bytes = a4 ? (tiles.width + 1) / 2 : tiles.width;
      const long long index = (row_start + row) * tiles.groups + group;
      value = read_dense_word(tiles.activations + index * bytes,
                              4 * (first_word + word), tiles.width, a4);
    }
    shared.activations[row][word] = value;
  }
  for (int slot = thread; slot < kDenseColumns * kDenseWords;
       slot += kDenseThreads) {
    const int column = slot / kDenseWords;
    const int word = slot % kDenseWords;
    unsigned int value = 0;
    if (column_start + column < tiles.outputs) {
      const long long index = (column_start + column) * tiles.groups + group;
      value = read_dense_word(tiles.weights + index * tiles.packed_width,
                              4 * (first_word + word), tiles.width,
                              tiles.bits == 4);
    }
    shared.weights[word][column] = value;
  }
}

template <bool affine>
__device__ __forceinline__ void accumulate_dense_tile(const DenseTile& shared,
                                                      int row, int column,
                                                      GroupSums& sums) {
#pragma unroll
  for (int word = 0; word < kDenseWords; ++word) {
    const int weight = static_cast<int>(shared.weights[word][column]);
    sums.dot = __dp4a(static_cast<int>(shared.activations[row][word]), weight,
                      sums.dot);
    if (affine && row == 0) {
      sums.weight_sum = __dp4a(0x01010101, weight, sums.weight_sum);
    }
  }
}

template <bool affine, bool min_offset>
__device__ __forceinline__ void project_dense_tiles(const PackedGroups& tiles,
                                                    DenseTile& shared,
                                                    double* result) {
  const long long row_tiles = (tiles.rows + kDenseRows - 1) / kDenseRows;
  const long long column_tiles =
      (tiles.outputs + kDenseColumns - 1) / kDenseColumns;
  const int thread = threadIdx.x;
  const int row = thread / kDenseColumns;
  const int column = thread % kDenseColumns;
  const int words = (tiles.width + 3) / 4;

  for (long long tile = blockIdx.x; tile < row_tiles * column_tiles;
       tile += gridDim.x) {
    const long long row_start = tile / column_tiles * kDenseRows;
    const long long column_start = tile % column_tiles * kDenseColumns;
    const long long result_row = row_start + row;
    const long long result_column = column_start + column;
    const bool live = result_row < tiles.rows && result_column < tiles.outputs;
    double output = 0.0;
    for (long long group = 0; group < tiles.groups; ++group) {
      GroupSums sums{0, 0};
      for (int first = 0; first < words; first += kDenseWords) {
        load_dense_tile(tiles, shared, row_start, column_start, group, first,
                        thread);
        __syncthreads();
        if (live) {
          accumulate_dense_tile<affine>(shared, row, column, sums);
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
    if (live) {
      result[result_row * tiles.outputs + result_column] = output;
    }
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

template <bool sparse>
__device__ __forceinline__ void project_fused(const PackedGroups& tiles,
                                              const FusedOutput& epilogue) {
  if (tiles.minimums != nullptr) {
    project<sparse, true, true>(tiles, epilogue);
  } else if (tiles.zero_points != nullptr) {
    project<sparse, true>(tiles, epilogue);
  } else {
    project<sparse, false>(tiles, epilogue);
  }
}

}  // namespace

extern "C" __global__ void quik_tiled_dense_projection(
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
  if (minimums != nullptr) {
    project_dense_tiles<true, true>(tiles, shared, result);
  } else if (zero_points != nullptr) {
    project_dense_tiles<true, false>(tiles, shared, result);
  } else {
    project_dense_tiles<false, false>(tiles, shared, result);
  }
}

extern "C" __global__ void quik_grouped_projection(
    const unsigned char* activations, const float* activation_scales,
    const unsigned char* weights, const float* weight_scales, double* result,
    long long rows, long long outputs, long long groups, int width,
    int packed_width, int bits, int activation_bits) {
  project<false, false>({activations, activation_scales, weights, weight_scales,
                         nullptr, nullptr, nullptr, rows, outputs, groups,
                         width, packed_width, bits, activation_bits},
                        GroupOutput{result});
}

extern "C" __global__ void quik_sparse_24_projection(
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

extern "C" __global__ void quik_affine_grouped_projection(
    const unsigned char* activations, const float* activation_scales,
    const unsigned char* weights, const float* weight_scales, double* result,
    const int* zero_points, long long rows, long long outputs, long long groups,
    int width, int packed_width, int bits, int activation_bits) {
  project<false, true>({activations, activation_scales, weights, weight_scales,
                        nullptr, zero_points, nullptr, rows, outputs, groups,
                        width, packed_width, bits, activation_bits},
                       GroupOutput{result});
}

extern "C" __global__ void quik_affine_sparse_24_projection(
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

extern "C" __global__ void quik_min_offset_grouped_projection(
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

extern "C" __global__ void quik_min_offset_sparse_24_projection(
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

extern "C" __global__ void quik_fused_grouped_projection(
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
    project_fused<true>(tiles, epilogue);
  } else {
    project_fused<false>(tiles, epilogue);
  }
}
