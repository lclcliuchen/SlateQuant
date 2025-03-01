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

template <bool sparse, bool affine, bool min_offset = false>
__device__ __forceinline__ void project(
    const unsigned char* activations, const float* activation_scales,
    const unsigned char* weights, const float* weight_scales, double* result,
    const unsigned char* masks, const int* zero_points, const float* minimums,
    long long rows, long long outputs, long long groups, int width,
    int packed_width, int bits) {
  const int warps_per_block = blockDim.x / warpSize;
  const int lane = threadIdx.x % warpSize;
  const long long start = static_cast<long long>(blockIdx.x) * warps_per_block +
                          threadIdx.x / warpSize;
  const long long stride = static_cast<long long>(gridDim.x) * warps_per_block;
  const int mask_width = (width + 7) / 8;
  for (long long cell = start; cell < rows * outputs; cell += stride) {
    const long long row = cell / outputs;
    const long long column = cell % outputs;
    double output = 0.0;
    for (long long group = 0; group < groups; ++group) {
      const long long activation_tile = row * groups + group;
      const long long weight_tile = column * groups + group;
      const auto* activation = activations + activation_tile * width;
      const auto* weight = weights + weight_tile * packed_width;
      const auto* mask = sparse ? masks + weight_tile * mask_width : nullptr;
      const GroupSums sums = bits == 4 ? group_product<true, sparse, affine>(
                                             activation, weight, mask, width)
                                       : group_product<false, sparse, affine>(
                                             activation, weight, mask, width);
      if (lane == 0) {
        // The raw dot fits int32. The corrected dot can exceed it.
        const long long dot =
            affine ? static_cast<long long>(sums.dot) -
                         static_cast<long long>(zero_points[activation_tile]) *
                             sums.weight_sum
                   : sums.dot;
        double product = static_cast<double>(dot) *
                         activation_scales[activation_tile] *
                         weight_scales[weight_tile];
        if (min_offset) {
          product += static_cast<double>(minimums[activation_tile]) *
                     sums.weight_sum * weight_scales[weight_tile];
        }
        output += product;
      }
    }
    if (lane == 0) {
      result[cell] = output;
    }
  }
}

}  // namespace

extern "C" __global__ void quik_grouped_projection(
    const unsigned char* activations, const float* activation_scales,
    const unsigned char* weights, const float* weight_scales, double* result,
    long long rows, long long outputs, long long groups, int width,
    int packed_width, int bits) {
  project<false, false>(activations, activation_scales, weights, weight_scales,
                        result, nullptr, nullptr, nullptr, rows, outputs,
                        groups, width, packed_width, bits);
}

extern "C" __global__ void quik_sparse_24_projection(
    const unsigned char* activations, const float* activation_scales,
    const unsigned char* weights, const float* weight_scales, double* result,
    const unsigned char* masks, long long rows, long long outputs,
    long long groups, int width, int packed_width, int bits) {
  project<true, false>(activations, activation_scales, weights, weight_scales,
                       result, masks, nullptr, nullptr, rows, outputs, groups,
                       width, packed_width, bits);
}

extern "C" __global__ void quik_affine_grouped_projection(
    const unsigned char* activations, const float* activation_scales,
    const unsigned char* weights, const float* weight_scales, double* result,
    const int* zero_points, long long rows, long long outputs, long long groups,
    int width, int packed_width, int bits) {
  project<false, true>(activations, activation_scales, weights, weight_scales,
                       result, nullptr, zero_points, nullptr, rows, outputs,
                       groups, width, packed_width, bits);
}

extern "C" __global__ void quik_affine_sparse_24_projection(
    const unsigned char* activations, const float* activation_scales,
    const unsigned char* weights, const float* weight_scales, double* result,
    const unsigned char* masks, const int* zero_points, long long rows,
    long long outputs, long long groups, int width, int packed_width,
    int bits) {
  project<true, true>(activations, activation_scales, weights, weight_scales,
                      result, masks, zero_points, nullptr, rows, outputs,
                      groups, width, packed_width, bits);
}

extern "C" __global__ void quik_min_offset_grouped_projection(
    const unsigned char* activations, const float* activation_scales,
    const unsigned char* weights, const float* weight_scales, double* result,
    const int* zero_points, const float* minimums, long long rows,
    long long outputs, long long groups, int width, int packed_width,
    int bits) {
  project<false, true, true>(
      activations, activation_scales, weights, weight_scales, result, nullptr,
      zero_points, minimums, rows, outputs, groups, width, packed_width, bits);
}

extern "C" __global__ void quik_min_offset_sparse_24_projection(
    const unsigned char* activations, const float* activation_scales,
    const unsigned char* weights, const float* weight_scales, double* result,
    const unsigned char* masks, const int* zero_points, const float* minimums,
    long long rows, long long outputs, long long groups, int width,
    int packed_width, int bits) {
  project<true, true, true>(activations, activation_scales, weights,
                            weight_scales, result, masks, zero_points, minimums,
                            rows, outputs, groups, width, packed_width, bits);
}
