// Signed activation codes by packed INT4 or INT8 weights. Each warp computes
// one output at a time.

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

__device__ __forceinline__ unsigned int unpack_nibbles(
    const unsigned char* codes, int first, int width) {
  unsigned int lanes = 0;
#pragma unroll
  for (int lane = 0; lane < 4; ++lane) {
    const int index = first + lane;
    if (index < width) {
      const int nibble = (codes[index / 2] >> (4 * (index % 2))) & 15;
      const int code = (nibble ^ 8) - 8;
      lanes |= (static_cast<unsigned int>(code) & 255) << (8 * lane);
    }
  }
  return lanes;
}

__device__ __forceinline__ unsigned int masked_activations(
    const unsigned char* activations, const unsigned char* masks, int block,
    int width) {
  const int mask = (masks[block / 2] >> (4 * (block % 2))) & 15;
  const int first = __ffs(mask) - 1;
  const int second = __ffs(mask & (mask - 1)) - 1;
  const int base = block * 4;
  const unsigned int low =
      first >= 0 && base + first < width ? activations[base + first] : 0;
  const unsigned int high =
      second >= 0 && base + second < width ? activations[base + second] : 0;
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

template <bool int4, bool sparse, bool affine>
__device__ __forceinline__ GroupSums
group_product(const unsigned char* activations, const unsigned char* weights,
              const unsigned char* masks, int width) {
  const int lane = threadIdx.x % warpSize;
  GroupSums sums{0, 0};
  if (sparse) {
    const int blocks = (width + 3) / 4;
    for (int block = 2 * lane; block < blocks; block += 2 * warpSize) {
      unsigned int input = masked_activations(activations, masks, block, width);
      if (block + 1 < blocks) {
        input |= masked_activations(activations, masks, block + 1, width) << 16;
      }
      const unsigned int weight =
          int4 ? unpack_nibbles(weights, 2 * block, 2 * blocks)
               : pack_bytes(weights, 2 * block, 2 * blocks);
      accumulate<affine>(sums, input, weight);
    }
  } else {
    for (int index = 4 * lane; index < width; index += 4 * warpSize) {
      const unsigned int input = pack_bytes(activations, index, width);
      const unsigned int weight = int4 ? unpack_nibbles(weights, index, width)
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
};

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
  for (long long cell = start; cell < tiles.rows * tiles.outputs;
       cell += stride) {
    const long long row = cell / tiles.outputs;
    const long long column = cell % tiles.outputs;
    double output = 0.0;
    for (long long group = 0; group < tiles.groups; ++group) {
      const long long activation_tile = row * tiles.groups + group;
      const long long weight_tile = column * tiles.groups + group;
      const auto* activation =
          tiles.activations + activation_tile * tiles.width;
      const auto* weight = tiles.weights + weight_tile * tiles.packed_width;
      const auto* mask =
          sparse ? tiles.masks + weight_tile * mask_width : nullptr;
      const GroupSums sums = tiles.bits == 4
                                 ? group_product<true, sparse, affine>(
                                       activation, weight, mask, tiles.width)
                                 : group_product<false, sparse, affine>(
                                       activation, weight, mask, tiles.width);
      if (lane == 0) {
        // The raw dot fits int32. The corrected dot can exceed it.
        const long long dot =
            affine ? static_cast<long long>(sums.dot) -
                         static_cast<long long>(
                             tiles.zero_points[activation_tile]) *
                             sums.weight_sum
                   : sums.dot;
        double product = static_cast<double>(dot) *
                         tiles.activation_scales[activation_tile] *
                         tiles.weight_scales[weight_tile];
        if (min_offset) {
          product += static_cast<double>(tiles.minimums[activation_tile]) *
                     sums.weight_sum * tiles.weight_scales[weight_tile];
        }
        output += product;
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

extern "C" __global__ void quik_grouped_projection(
    const unsigned char* activations, const float* activation_scales,
    const unsigned char* weights, const float* weight_scales, double* result,
    long long rows, long long outputs, long long groups, int width,
    int packed_width, int bits) {
  project<false, false>(
      {activations, activation_scales, weights, weight_scales, nullptr, nullptr,
       nullptr, rows, outputs, groups, width, packed_width, bits},
      GroupOutput{result});
}

extern "C" __global__ void quik_sparse_24_projection(
    const unsigned char* activations, const float* activation_scales,
    const unsigned char* weights, const float* weight_scales, double* result,
    const unsigned char* masks, long long rows, long long outputs,
    long long groups, int width, int packed_width, int bits) {
  project<true, false>(
      {activations, activation_scales, weights, weight_scales, masks, nullptr,
       nullptr, rows, outputs, groups, width, packed_width, bits},
      GroupOutput{result});
}

extern "C" __global__ void quik_affine_grouped_projection(
    const unsigned char* activations, const float* activation_scales,
    const unsigned char* weights, const float* weight_scales, double* result,
    const int* zero_points, long long rows, long long outputs, long long groups,
    int width, int packed_width, int bits) {
  project<false, true>(
      {activations, activation_scales, weights, weight_scales, nullptr,
       zero_points, nullptr, rows, outputs, groups, width, packed_width, bits},
      GroupOutput{result});
}

extern "C" __global__ void quik_affine_sparse_24_projection(
    const unsigned char* activations, const float* activation_scales,
    const unsigned char* weights, const float* weight_scales, double* result,
    const unsigned char* masks, const int* zero_points, long long rows,
    long long outputs, long long groups, int width, int packed_width,
    int bits) {
  project<true, true>(
      {activations, activation_scales, weights, weight_scales, masks,
       zero_points, nullptr, rows, outputs, groups, width, packed_width, bits},
      GroupOutput{result});
}

extern "C" __global__ void quik_min_offset_grouped_projection(
    const unsigned char* activations, const float* activation_scales,
    const unsigned char* weights, const float* weight_scales, double* result,
    const int* zero_points, const float* minimums, long long rows,
    long long outputs, long long groups, int width, int packed_width,
    int bits) {
  project<false, true, true>(
      {activations, activation_scales, weights, weight_scales, nullptr,
       zero_points, minimums, rows, outputs, groups, width, packed_width, bits},
      GroupOutput{result});
}

extern "C" __global__ void quik_min_offset_sparse_24_projection(
    const unsigned char* activations, const float* activation_scales,
    const unsigned char* weights, const float* weight_scales, double* result,
    const unsigned char* masks, const int* zero_points, const float* minimums,
    long long rows, long long outputs, long long groups, int width,
    int packed_width, int bits) {
  project<true, true, true>(
      {activations, activation_scales, weights, weight_scales, masks,
       zero_points, minimums, rows, outputs, groups, width, packed_width, bits},
      GroupOutput{result});
}

extern "C" __global__ void quik_fused_grouped_projection(
    const unsigned char* activations, const float* activation_scales,
    const unsigned char* weights, const float* weight_scales, float* result,
    const unsigned char* masks, const int* zero_points, const float* minimums,
    const float* residual_source, const long long* residual_columns,
    const float* residual_weight, const float* bias, long long rows,
    long long outputs, long long groups, int width, int packed_width, int bits,
    long long row_stride, long long lane_stride, int residual_count) {
  const PackedGroups tiles{
      activations, activation_scales, weights, weight_scales, masks,
      zero_points, minimums,          rows,    outputs,       groups,
      width,       packed_width,      bits};
  const FusedOutput epilogue{
      result, residual_source, residual_columns, residual_weight,
      bias,   row_stride,      lane_stride,      residual_count};
  if (masks != nullptr) {
    project_fused<true>(tiles, epilogue);
  } else {
    project_fused<false>(tiles, epilogue);
  }
}
