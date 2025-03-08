// CUDA-side reduction, quantization, and packing for validated FP32 rows.

namespace {

constexpr unsigned int kWarpMask = 0xffffffffu;
constexpr float kMinimumScale = 1.1754943508222875e-38f;

struct ActivationGroups {
  const float* rows;
  unsigned char* codes;
  float* scales;
  int* zero_points;
  long long row_count;
  long long inputs;
  long long groups;
  long long row_stride;
  long long input_stride;
  int width;
  int bits;
};

__device__ __forceinline__ int clamp_code(int value, int lower, int upper) {
  return value < lower ? lower : (value > upper ? upper : value);
}

template <bool affine>
__device__ __forceinline__ int quantized_code(float value, float scale,
                                              int zero_point, int shift) {
  if (affine) {
    const int rounded = __double2int_rn(__ddiv_rn(value, scale));
    return clamp_code(rounded + zero_point, -shift, shift - 1);
  }
  const int rounded = __float2int_rn(__fdiv_rn(value, scale));
  return clamp_code(rounded, 1 - shift, shift - 1);
}

template <bool affine>
__device__ __forceinline__ void quantize(const ActivationGroups& groups) {
  const int lane = threadIdx.x % warpSize;
  const int warps = blockDim.x / warpSize;
  const long long start =
      static_cast<long long>(blockIdx.x) * warps + threadIdx.x / warpSize;
  const long long stride = static_cast<long long>(gridDim.x) * warps;
  const int shift = 1 << (groups.bits - 1);
  const int bytes = groups.bits == 4 ? (groups.width + 1) / 2 : groups.width;

  for (long long tile = start; tile < groups.row_count * groups.groups;
       tile += stride) {
    const long long row = tile / groups.groups;
    const long long column = (tile % groups.groups) * groups.width;
    const long long remaining = groups.inputs - column;
    const int live = remaining < groups.width ? remaining : groups.width;
    const float* input =
        groups.rows + row * groups.row_stride + column * groups.input_stride;
    float lower = 0.0f;
    float upper = 0.0f;
    for (int k = lane; k < live; k += warpSize) {
      const float value = input[k * groups.input_stride];
      const float candidate = affine || value >= 0.0f ? value : -value;
      upper = candidate > upper ? candidate : upper;
      if (affine) {
        lower = value < lower ? value : lower;
      }
    }
    for (int distance = warpSize / 2; distance != 0; distance /= 2) {
      const float high = __shfl_down_sync(kWarpMask, upper, distance);
      upper = high > upper ? high : upper;
      if (affine) {
        const float low = __shfl_down_sync(kWarpMask, lower, distance);
        lower = low < lower ? low : lower;
      }
    }

    float scale = 1.0f;
    int zero_point = 0;
    if (lane == 0) {
      // PyTorch CUDA divides by these CPU scalars via a reciprocal multiply.
      // Keep that rounding before rounding individual activation codes.
      if (affine) {
        const double range = static_cast<double>(upper) - lower;
        if (range != 0.0) {
          const double reciprocal = groups.bits == 4 ? 1.0 / 15.0 : 1.0 / 255.0;
          const double step = range * reciprocal;
          scale =
              static_cast<float>(step < kMinimumScale ? kMinimumScale : step);
          const int zero = __double2int_rn(__ddiv_rn(-lower, scale));
          zero_point = clamp_code(zero, 0, 2 * shift - 1) - shift;
        }
        groups.zero_points[tile] = zero_point;
      } else if (upper != 0.0f) {
        const float reciprocal = groups.bits == 4 ? 1.0f / 7.0f : 1.0f / 127.0f;
        const float step = upper * reciprocal;
        scale = step < kMinimumScale ? kMinimumScale : step;
      }
      groups.scales[tile] = scale;
    }
    scale = __shfl_sync(kWarpMask, scale, 0);
    if (affine) {
      zero_point = __shfl_sync(kWarpMask, zero_point, 0);
    }

    unsigned char* packed = groups.codes + tile * bytes;
    const int codes_per_byte = groups.bits == 4 ? 2 : 1;
    for (int i = lane; i < bytes; i += warpSize) {
      const int k = i * codes_per_byte;
      const int first =
          k < live ? quantized_code<affine>(input[k * groups.input_stride],
                                            scale, zero_point, shift)
                   : zero_point;
      if (codes_per_byte == 1) {
        packed[i] = static_cast<unsigned char>(first);
      } else {
        // Logical padding quantizes like zero. The unused high nibble stays
        // zero.
        int second = 0;
        if (k + 1 < groups.width) {
          second = k + 1 < live ? quantized_code<affine>(
                                      input[(k + 1) * groups.input_stride],
                                      scale, zero_point, shift)
                                : zero_point;
        }
        packed[i] =
            static_cast<unsigned char>((first & 15) | ((second & 15) << 4));
      }
    }
  }
}

}  // namespace

extern "C" __global__ void quik_quantize_symmetric(
    const float* rows, unsigned char* codes, float* scales, int* zero_points,
    long long row_count, long long inputs, long long groups,
    long long row_stride, long long input_stride, int width, int bits) {
  quantize<false>({rows, codes, scales, zero_points, row_count, inputs, groups,
                   row_stride, input_stride, width, bits});
}

extern "C" __global__ void quik_quantize_affine(
    const float* rows, unsigned char* codes, float* scales, int* zero_points,
    long long row_count, long long inputs, long long groups,
    long long row_stride, long long input_stride, int width, int bits) {
  quantize<true>({rows, codes, scales, zero_points, row_count, inputs, groups,
                  row_stride, input_stride, width, bits});
}
